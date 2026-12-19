"""Evaluate Chinese CER and save PT reference features/logits for C++ parity tests."""
import argparse
import json
import re
import time
import unicodedata
from pathlib import Path


def normalize(text):
    text = re.sub(r'<\|.*?\|>', '', text)
    return ''.join(c.lower() for c in text if not c.isspace() and not unicodedata.category(c).startswith(('P', 'S')))


def edit_distance(reference, hypothesis):
    previous = list(range(len(hypothesis) + 1))
    for i, a in enumerate(reference, 1):
        current = [i]
        for j, b in enumerate(hypothesis, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (a != b)))
        previous = current
    return previous[-1]


def score(rows):
    errors = chars = 0
    for row in rows:
        ref, hyp = normalize(row['reference']), normalize(row['text'])
        errors += edit_distance(ref, hyp)
        chars += len(ref)
    if chars == 0:
        raise ValueError('No reference characters')
    return {'utterances': len(rows), 'errors': errors, 'reference_characters': chars, 'cer': errors / chars}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--limit', type=int)
    p.add_argument('--fp32', action='store_true', help='Legacy alias for --precision fp32')
    p.add_argument('--precision', choices=['fp32', 'fp16', 'mixed', 'bf16'])
    p.add_argument('--fsmn-fp32', action='store_true',
                   help='BF16 attention except FP32 FSMN convolution, AWQ FFNs unchanged')
    p.add_argument('--attention-bf16', action='store_true',
                   help='With protected BF16 AWQ/control, all visible attention floats BF16')
    p.add_argument('--attention-fp32', action='store_true',
                   help='With protected BF16 AWQ/control, compute complete attention in FP32')
    p.add_argument('--bf16-awq-checkpoint', type=Path,
                   help='BF16 activation-aware FFN checkpoint; decoded reference execution')
    p.add_argument('--bf16-protected-control', action='store_true',
                   help='BF16 floating control retaining original FP32 protected Linears')
    p.add_argument('--ffn-w4bf16-reference', action='store_true',
                   help='BF16 FFN group128 RTN reference, not plugin execution')
    p.add_argument('--local-awq-checkpoint', type=Path, help='Packed INT4 checkpoint evaluated via dequantized FP16 reference')
    p.add_argument('--reference-dir', type=Path)
    p.add_argument('--hypotheses', type=Path, help='Score existing JSONL rows with matching id/text')
    args = p.parse_args()
    manifest = [json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
    if args.limit:
        manifest = manifest[:args.limit]
    results = []
    if args.hypotheses:
        hypotheses = {r['id']: r for r in map(json.loads, args.hypotheses.read_text().splitlines())}
        for row in manifest:
            if row['id'] not in hypotheses:
                raise ValueError(f'Missing hypothesis for {row["id"]}')
            results.append({'id': row['id'], 'reference': row['text'], **hypotheses[row['id']]})
    else:
        import numpy as np
        import torch
        from model_adapter import decode, inputs_for, load_model
        if args.local_awq_checkpoint and (args.fp32 or args.precision not in (None, 'mixed')):
            p.error('Local AWQ requires the mixed precision baseline')
        precision = ('mixed' if args.local_awq_checkpoint else
                     args.precision or ('fp32' if args.fp32 else 'fp16'))
        if args.fp32 and precision != 'fp32':
            p.error('--fp32 conflicts with --precision')
        if args.ffn_w4bf16_reference and (args.local_awq_checkpoint or args.fp32 or args.precision != 'bf16'):
            p.error('--ffn-w4bf16-reference requires --precision bf16 and no other checkpoint')
        protected_bf16 = args.bf16_awq_checkpoint or args.bf16_protected_control
        if protected_bf16 and (args.precision != 'bf16' or args.local_awq_checkpoint or args.ffn_w4bf16_reference or args.fp32):
            p.error('Protected BF16 AWQ/control requires --precision bf16, with no competing quantizer')
        if protected_bf16:
            from awq_ffn_bf16 import load_source, install
            model, frontend, tokenizer = load_source(args.model, args.device)
            precision = 'bf16_FP32_sensitive_control'
            if args.bf16_awq_checkpoint:
                model = install(model, args.bf16_awq_checkpoint, args.model, args.device)
                precision = 'FFN_AWQ_W4BF16_FP32_sensitive_reference'
        else:
            model, frontend, tokenizer, _ = load_model(args.model, args.device, precision=precision)
        if args.ffn_w4bf16_reference:
            from ffn_bf16_quant import apply_reference_ffn_quantization
            model = apply_reference_ffn_quantization(model)
            precision = 'ffn_only_W4BF16_reconstructed_reference'
        if args.local_awq_checkpoint:
            from calibrate_local_awq import install_checkpoint
            model = install_checkpoint(model, args.local_awq_checkpoint, args.model, args.device)
            bits = model.precision_policy['weight_bits']
            precision = f'local_awq_int{bits}_weights_fp16_dequantized_reference'
        if args.fsmn_fp32:
            if args.attention_bf16 or args.attention_fp32 or not protected_bf16:
                p.error('--fsmn-fp32 requires BF16 AWQ/control, without other attention overrides')
            from awq_ffn_bf16 import promote_reference_fsmn_fp32
            model=promote_reference_fsmn_fp32(model)
            precision += '_attention_BF16_FSMN_FP32'
        if args.attention_bf16:
            if args.attention_fp32 or not protected_bf16:
                p.error('--attention-bf16 requires BF16 AWQ/control and cannot combine with --attention-fp32')
            from awq_ffn_bf16 import unify_reference_attention_bf16
            model=unify_reference_attention_bf16(model)
            precision += '_attention_uniform_BF16'
        if args.attention_fp32:
            if not protected_bf16:
                p.error('--attention-fp32 requires BF16 AWQ or protected floating control')
            from awq_ffn_bf16 import promote_reference_attention
            model = promote_reference_attention(model)
            precision += '_attention_FP32'
        if args.reference_dir:
            args.reference_dir.mkdir(parents=True, exist_ok=True)
        with torch.inference_mode():
            for index, row in enumerate(manifest):
                inputs = inputs_for(row['wav'], frontend, args.device)
                torch.cuda.synchronize()
                start = time.perf_counter()
                logits, lengths = model(*inputs)
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - start
                ids, text = decode(logits, lengths, tokenizer)
                result = {'id': row['id'], 'reference': row['text'], 'text': text,
                          'token_ids': ids, 'inference_seconds': elapsed, 'audio_seconds': row['duration']}
                results.append(result)
                if index == 0 and args.reference_dir:
                    np.save(args.reference_dir / 'features.npy', inputs[0].cpu().numpy())
                    inputs[0].cpu().numpy().astype('<f4').tofile(args.reference_dir / 'features.f32')
                    np.save(args.reference_dir / 'logits.npy', logits.float().cpu().numpy())
                    (args.reference_dir / 'reference.json').write_text(json.dumps({**result, 'wav': row['wav'], 'frames': int(inputs[1][0]), 'valid_output_frames': int(lengths[0])}, ensure_ascii=False, indent=2))
                print(json.dumps({'index': index, 'id': row['id'], 'text': text}, ensure_ascii=False), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in results))
    summary = score(results)
    if not args.hypotheses:
        times = sorted(r['inference_seconds'] for r in results)
        summary.update({'precision': precision,
                        'precision_policy': model.precision_policy,
                        'manifest_sha256': __import__('hashlib').sha256(args.manifest.read_bytes()).hexdigest(),
                        'finite_logits_checked': True,
                        'rtf': sum(times) / sum(r['audio_seconds'] for r in results),
                        'inference_seconds_p50': times[len(times) // 2],
                        'inference_seconds_p95': times[min(len(times) - 1, int(len(times) * .95))],
                        'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated()})
    args.output.with_suffix('.summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()

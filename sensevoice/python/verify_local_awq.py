"""Audit local INT4 weight artifacts and independently rescore dev/test JSONL.

Passing this gate proves reference accuracy/storage only, not native integer
execution, performance, or TensorRT interoperability.
"""
import argparse
import json
from pathlib import Path

import torch

from evaluate import score
from local_awq import FORMAT, PackedInt4Linear
from model_adapter import sha256
from precision import DEFAULT_POLICY, load_precision_policy


def read_rows(path):
    rows = [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]
    ids = [r['id'] for r in rows]
    if not rows or len(ids) != len(set(ids)):
        raise ValueError(f'Empty or duplicate IDs: {path}')
    return rows


def rescore(manifest_path, hypotheses_path, expected_checkpoint_hash=None):
    manifest = read_rows(manifest_path)
    hypotheses = read_rows(hypotheses_path)
    by_id = {r['id']: r for r in hypotheses}
    if set(by_id) != {r['id'] for r in manifest}:
        raise ValueError(f'Incomplete or extra hypotheses: {hypotheses_path}')
    if any(by_id[r['id']]['reference'] != r['text'] for r in manifest):
        raise ValueError('Hypothesis file has mismatched reference text')
    result = score([{'reference': r['text'], 'text': by_id[r['id']]['text']} for r in manifest])
    summary = json.loads(Path(hypotheses_path).with_suffix('.summary.json').read_text())
    if summary.get('manifest_sha256') != sha256(manifest_path):
        raise ValueError('Manifest hash mismatch in evaluation summary')
    if not summary.get('finite_logits_checked'):
        raise ValueError('Evaluation must check finite logits')
    if expected_checkpoint_hash is not None:
        if summary.get('precision_policy', {}).get('checkpoint_sha256') != expected_checkpoint_hash:
            raise ValueError('Evaluation used a different INT4 checkpoint')
    for key in ('errors', 'reference_characters', 'utterances', 'cer'):
        if result[key] != summary[key]:
            raise ValueError(f'Independent rescore differs in {key}: {hypotheses_path}')
    return {**result, 'hypotheses_sha256': sha256(hypotheses_path)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True, help='jetson_sensevoice_test directory')
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--result-suffix', help='Evaluation filenames: dev_SUFFIX.jsonl/test_SUFFIX.jsonl')
    args = p.parse_args()
    root = args.root
    policy = load_precision_policy()
    checkpoint_hash = sha256(args.checkpoint)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    if checkpoint.get('kind') != 'local_awq_packed_reference' or checkpoint.get('schema_version') != 1:
        raise ValueError('Expected INT4 checkpoint; INT8 work is archived')
    bits = 4
    artifact_format, layer_class = FORMAT, PackedInt4Linear
    suffix = args.result_suffix or 'local_awq_v1'
    if checkpoint['model_sha256'] != sha256(args.model / 'model.pt'):
        raise ValueError('Source model hash mismatch')
    if checkpoint['policy_sha256'] != sha256(DEFAULT_POLICY):
        raise ValueError('Precision policy hash mismatch')
    manifests = {
        'train': root / 'manifests/calibration.jsonl',
        'dev': root / 'manifests/diagnostic_dev.jsonl',
        'test': root / 'manifests/evaluation.jsonl',
    }
    rows = {name: read_rows(path) for name, path in manifests.items()}
    for name, items in rows.items():
        if any(r.get('split') != name for r in items):
            raise ValueError(f'Wrong corpus split: {name}')
    for left, right in (('train', 'dev'), ('train', 'test'), ('dev', 'test')):
        for key in ('id', 'speaker', 'wav'):
            if {r[key] for r in rows[left]} & {r[key] for r in rows[right]}:
                raise ValueError(f'{key} overlap between {left} and {right}')
    if checkpoint['manifest_sha256'] != sha256(manifests['train']):
        raise ValueError('Calibration manifest hash mismatch')
    packed_count = packed_bytes = floating_bytes = 0
    layers = checkpoint['layers']
    for name, artifact in layers.items():
        if artifact.get('format') != artifact_format or artifact['group_size'] != 128:
            raise ValueError(f'Wrong weight format/group size: {name}')
        layer = layer_class.from_artifact(artifact, 'cpu')
        packed_count += layer.in_features * layer.out_features
        packed_bytes += sum(t.numel() * t.element_size() for t in artifact.values() if torch.is_tensor(t))
        if any(k.startswith(name + '.') for k in checkpoint['floating_state']):
            raise ValueError(f'Quantized layer retains floating weights: {name}')
    for name, t in checkpoint['floating_state'].items():
        if t.is_floating_point() and not torch.isfinite(t).all():
            raise ValueError(f'Nonfinite floating checkpoint tensor: {name}')
        floating_bytes += t.numel() * t.element_size()
    for name in policy['fp32_linears']:
        name = 'model.' + name
        if name in layers or checkpoint['floating_state'][name + '.weight'].dtype != torch.float32:
            raise ValueError(f'Sensitive Linear is not retained FP32: {name}')
    cases = {}
    for split in ('dev', 'test'):
        baseline_name = 'dev_mixed' if split == 'dev' else 'test_mixed'
        baseline = rescore(manifests[split], root / 'reports' / f'{baseline_name}.jsonl')
        quantized = rescore(manifests[split], root / 'reports' / f'{split}_{suffix}.jsonl', checkpoint_hash)
        delta = quantized['cer'] - baseline['cer']
        cases[split] = {'baseline': baseline, f'int{bits}_reference': quantized,
                        'absolute_cer_increase': delta,
                        'within_threshold': delta <= policy['max_absolute_cer_increase']}
    report = {
        'status': 'reference_accuracy_passed' if all(v['within_threshold'] for v in cases.values()) else 'reference_accuracy_failed',
        'algorithm': 'independent_awq_style_channel_scale_search_NOT_ModelOpt',
        'execution': f'dequantized_FP16_reference_NOT_native_INT{bits}',
        'weight_bits': bits,
        'checkpoint_sha256': checkpoint_hash,
        'packing_format': artifact_format, 'quantized_layers': len(layers),
        f'int{bits}_weight_parameters': packed_count,
        'packed_layer_bytes_including_scales': packed_bytes,
        'retained_floating_state_bytes': floating_bytes,
        'checkpoint_bytes': args.checkpoint.stat().st_size,
        'source_checkpoint_bytes': (args.model / 'model.pt').stat().st_size,
        'source_to_packed_file_size_ratio': (args.model / 'model.pt').stat().st_size / args.checkpoint.stat().st_size,
        'calibration_utterances': len(rows['train']),
        'disjoint_ids_speakers_paths': True,
        'max_absolute_cer_increase': policy['max_absolute_cer_increase'],
        'results': cases,
        f'native_tensorrt_int{bits}_verified': False,
        'remaining': ['plugin-specific weight repack and small-matrix parity',
                      'packed ONNX export and TensorRT build with FP32 protection',
                      'native TensorRT/C++ CER, performance and streaming verification',
                      'Jetson SM87/TRT10.7 rebuild and verification'],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    if report['status'] != 'reference_accuracy_passed':
        raise SystemExit(1)


if __name__ == '__main__':
    main()

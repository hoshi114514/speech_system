"""AWQ activation-aware FFN calibration with BF16 execution/Flow packing.

This adapts this project's independent AWQ-style channel-scale search, NOT the
Flow RTN-only policy or NVIDIA ModelOpt. Flow supplies only the packed layout
and CUDA BF16/FP32 execution contract. Reference kernels dequantize BF16 weights.
"""
import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from ffn_bf16_quant import FORMAT, quantize, dequantize
from local_awq import ActivationCollector
from model_adapter import InferenceModel, inputs_for, load_model, sha256
from precision import apply_bfloat16

PROTECTED = ('encoder.encoders.48.feed_forward.w_2', 'ctc.ctc_lo')
CONTRACT = {
    'schema_version': 1,
    'algorithm': 'independent_AWQ_activation_channel_scale_search_NOT_ModelOpt',
    'scope': 'FFN_only_except_protected', 'protected_fp32': list(PROTECTED),
    'group_size': 128, 'activation_dtype': 'bfloat16', 'scale_dtype': 'bfloat16',
    'packing': FORMAT, 'pre_scale': 'explicit_BF16_input_multiply_before_INT4_GEMM',
    'attention_quantized': False,
    'output_rounding': 'BF16_GEMM_output_then_separate_BF16_bias_Add',
}


class BF16AttentionBoundary(nn.Module):
    """All graph-visible floating attention intermediates BF16, no FP32 casts.

    Device GEMM/softmax internal accumulators are implementation-dependent.
    Integer shapes/bool masks are not floating precision changes.
    """
    def __init__(self, source):
        super().__init__()
        self.h, self.d_k = source.h, source.d_k
        self.linear_q_k_v = source.linear_q_k_v
        self.linear_out = source.linear_out
        self.fsmn_block = source.fsmn_block
        self.pad_fn = source.pad_fn
        self.dropout = source.dropout
        self.bfloat16()
        self.train(source.training)

    def forward(self, x, mask, mask_shfit_chunk=None, mask_att_chunk_encoder=None):
        batch, time, _ = x.shape
        q,k,v = self.linear_q_k_v(x.bfloat16()).chunk(3,dim=-1)
        qh=q.reshape(batch,time,self.h,self.d_k).transpose(1,2)
        kh=k.reshape(batch,time,self.h,self.d_k).transpose(1,2)
        vh=v.reshape(batch,time,self.h,self.d_k).transpose(1,2)
        fsmn_mask=mask.reshape(batch,-1,1)
        if mask_shfit_chunk is not None:
            fsmn_mask=fsmn_mask*mask_shfit_chunk
        masked_v=torch.where(fsmn_mask.bool(),v,torch.zeros_like(v))
        memory=self.fsmn_block(self.pad_fn(masked_v.transpose(1,2))).transpose(1,2)
        memory=self.dropout(memory+masked_v)
        memory=torch.where(fsmn_mask.bool(),memory,torch.zeros_like(memory))
        # Use the same BF16-rounded constant as the ONNX rewrite.
        multiplier=torch.tensor(self.d_k**-0.5,device=x.device,dtype=torch.bfloat16)
        scores=(qh*multiplier)@kh.transpose(-2,-1)
        attention_mask=mask if mask_att_chunk_encoder is None else mask*mask_att_chunk_encoder
        invalid=attention_mask.unsqueeze(1).eq(0)
        probs=self.dropout(torch.softmax(scores.masked_fill(invalid,-float('inf')),dim=-1).masked_fill(invalid,0.))
        context=(probs@vh).transpose(1,2).contiguous().reshape(batch,time,-1)
        return self.linear_out(context)+memory


def unify_reference_attention_bf16(wrapper):
    from precision import SafeAttention
    attention=[(name,module) for name,module in wrapper.named_modules() if isinstance(module,SafeAttention)]
    if len(attention)!=70:
        raise ValueError(f'Expected 70 SAN-M attention modules, got {len(attention)}')
    for name,module in attention:
        parent,_,child=name.rpartition('.')
        setattr(wrapper.get_submodule(parent),child,BF16AttentionBoundary(module))
    wrapper.precision_policy.update(attention_execution='uniform_BF16_graph_visible_intermediates',
                                    fp32_operations=['LayerNorm internal arithmetic/parameters',
                                                     'protected FFN and CTC Linear'],
                                    quantized_FFN_tensors_unchanged=True)
    return wrapper


class FP32FsmnBoundary(nn.Module):
    """Only convolution arithmetic FP32; return BF16 before residual addition."""
    def __init__(self, source):
        super().__init__()
        self.conv = source.float()

    def forward(self, x):
        return self.conv(x.float()).bfloat16()


def promote_reference_fsmn_fp32(wrapper):
    unify_reference_attention_bf16(wrapper)
    attention = [m for m in wrapper.modules() if isinstance(m, BF16AttentionBoundary)]
    for module in attention:
        module.fsmn_block = FP32FsmnBoundary(module.fsmn_block)
    wrapper.precision_policy.update(attention_execution='BF16_except_FSMN_Conv_FP32',
                                    fp32_operations=['FSMN convolution', 'LayerNorm internal arithmetic/parameters',
                                                     'protected FFN and CTC Linear'],
                                    fsmn_weight_origin='source_BF16_values_widened_to_FP32')
    return wrapper


class FP32AttentionBoundary(nn.Module):
    """Widen current attention values exactly; BF16 output matches ONNX cut."""
    def __init__(self, source):
        super().__init__()
        self.attention = source.float()

    def forward(self, x, mask, mask_shfit_chunk=None, mask_att_chunk_encoder=None):
        return self.attention(x.float(), mask, mask_shfit_chunk, mask_att_chunk_encoder).bfloat16()


def promote_reference_attention(wrapper):
    from precision import SafeAttention
    attention = [(name, module) for name, module in wrapper.named_modules()
                 if isinstance(module, SafeAttention)]
    if len(attention) != 70:
        raise ValueError(f'Expected 70 SAN-M attention modules, got {len(attention)}')
    for name, module in attention:
        parent, _, child = name.rpartition('.')
        setattr(wrapper.get_submodule(parent), child, FP32AttentionBoundary(module))
    wrapper.precision_policy.update(attention_execution='FP32_islands_BF16_output_boundary',
                                    attention_weight_origin='source_BF16_values_widened_to_FP32',
                                    quantized_FFN_tensors_unchanged=True)
    return wrapper


class ProtectedLinear(nn.Linear):
    """Compute sensitive Linear in FP32, cast to surrounding BF16 if required."""
    def __init__(self, weight, bias, output_bf16):
        nn.Module.__init__(self)
        self.out_features, self.in_features = weight.shape
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.bias = None if bias is None else nn.Parameter(bias, requires_grad=False)
        self.output_bf16 = output_bf16

    def forward(self, x):
        y = F.linear(x.float(), self.weight, self.bias)
        return y.bfloat16() if self.output_bf16 else y


def load_source(model_dir, device):
    # Preserve original FP32 protected weights BEFORE converting other weights.
    original, frontend, tokenizer, _ = load_model(model_dir, device, precision='fp32')
    model = original.model
    saved = {name: (model.get_submodule(name).weight.detach().clone(),
                    model.get_submodule(name).bias.detach().clone()
                    if model.get_submodule(name).bias is not None else None) for name in PROTECTED}
    policy = apply_bfloat16(model)
    for name, (weight, bias) in saved.items():
        parent, _, child = name.rpartition('.')
        setattr(model.get_submodule(parent), child,
                ProtectedLinear(weight, bias, output_bf16=not name.startswith('ctc.')))
    policy.update(contract=CONTRACT, protected_weights_from_original_FP32=True)
    return InferenceModel(model, precision='bf16', precision_policy=policy).to(device).eval(), frontend, tokenizer


def eligible(wrapper):
    return {name: module for name, module in wrapper.named_modules()
            if isinstance(module, nn.Linear) and module.weight.dtype == torch.bfloat16
            and (name.endswith('.feed_forward.w_1') or name.endswith('.feed_forward.w_2'))}


def search(module, stat, alpha_steps=10):
    if alpha_steps < 1:
        raise ValueError('alpha_steps must be positive')
    w = module.weight.detach().float()  # [N,K]
    x = stat['samples'].to(w.device).bfloat16()
    target = F.linear(x, module.weight, module.bias).float()
    if not torch.isfinite(target).all():
        raise FloatingPointError('Nonfinite unquantized local output')
    activation = stat['mean_abs'].to(w.device).float().clamp_min(1e-6)
    blocks = w.abs().reshape(w.size(0), -1, 128)
    relative_weight = (blocks / blocks.amax(-1, keepdim=True).clamp_min(1e-6)).reshape_as(w).mean(0).clamp_min(1e-6)
    candidates = [('rtn_control', torch.ones_like(activation))]
    for step in range(alpha_steps + 1):
        alpha = step / alpha_steps
        scale = (activation.pow(alpha) / relative_weight.pow(1 - alpha)).clamp(1e-2, 1e2)
        scale = scale / (scale.max() * scale.min()).sqrt()
        candidates.append((alpha, scale.reciprocal()))
    best = None
    rtn_mse = None
    with torch.no_grad():
        for alpha, input_scale in candidates:
            pre_scale = input_scale.bfloat16()
            transformed = (w / pre_scale.float()[None]).bfloat16()
            if not torch.isfinite(transformed).all():
                continue
            packed, scales, reconstructed_kn, _ = quantize(transformed.T.contiguous())
            scaled_x = x * pre_scale
            # Match the Flow plugin boundary: BF16 GEMM output is rounded
            # BEFORE the separate BF16 bias Add in the ONNX graph.
            output = F.linear(scaled_x, reconstructed_kn.T.contiguous(), None)
            if module.bias is not None:
                output = output + module.bias
            if not torch.isfinite(output).all():
                continue
            mse = float((output.float() - target).square().mean())
            if alpha == 'rtn_control':
                rtn_mse = mse
            if best is None or mse < best['mse']:
                best = {'packed_weight': packed.clone(), 'scales': scales.clone(),
                        'pre_scale': pre_scale.clone(), 'mse': mse, 'alpha': alpha}
    if best is None:
        raise FloatingPointError('No finite BF16 AWQ candidate')
    best.update(rtn_mse=rtn_mse, relative_mse=best['mse'] / max(float(target.square().mean()), 1e-12))
    return best


class _PluginGemm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, packed, scales, reference_weight):
        return F.linear(x, reference_weight)

    @staticmethod
    def symbolic(g, x, packed, scales, reference_weight):
        weight_shape = packed.type().sizes()
        if weight_shape is None or not isinstance(weight_shape[0], int) or not isinstance(weight_shape[1], int):
            raise ValueError('W4BF16 export requires constant packed weight shape')
        k, n = weight_shape[0], weight_shape[1] * 2
        output = g.op('trt.plugins::SenseVoiceFfnW4BF16Gemm', x, packed, scales,
                      gemm_k_i=k, gemm_n_i=n, group_size_i=128,
                      plugin_version_s='1', plugin_namespace_s='')
        shape = x.type().sizes()
        if shape is not None:
            output.setType(x.type().with_sizes([*shape[:-1], n]))
        return output


class AwqBf16Linear(nn.Module):
    """Packed storage plus explicit BF16 pre-scale; reference BF16 GEMM only."""
    def __init__(self, packed, scales, pre_scale, bias):
        super().__init__()
        k, half_n = packed.shape
        if packed.dtype != torch.int8 or k % 128 or scales.shape != (k // 128, half_n * 2):
            raise ValueError('Invalid Flow packed shape/dtype')
        if pre_scale.shape != (k,) or any(t.dtype != torch.bfloat16 for t in (scales, pre_scale)):
            raise ValueError('Expected BF16 scale/pre-scale')
        if any(not torch.isfinite(t).all() or not (t > 0).all() for t in (scales, pre_scale)):
            raise ValueError('Scales must be positive finite BF16')
        if bias is not None and (bias.dtype != torch.bfloat16 or bias.shape != (half_n * 2,) or not torch.isfinite(bias).all()):
            raise ValueError('Invalid bias')
        self.in_features, self.out_features = k, half_n * 2
        self.register_buffer('packed_weight', packed)
        self.register_buffer('scales', scales)
        self.register_buffer('pre_scale', pre_scale)
        self.register_buffer('bias', bias)
        self.register_buffer('_reference_weight', None, persistent=False)

    def forward(self, x):
        scaled = x.bfloat16() * self.pre_scale
        if self._reference_weight is None:
            self._reference_weight = dequantize(self.packed_weight, self.scales).T.contiguous()
        if torch.onnx.is_in_onnx_export():
            # Explicit eager cache is for tracing only. Symbolic emits packed
            # q/scales, never the dense reference_weight input.
            y = _PluginGemm.apply(scaled, self.packed_weight, self.scales, self._reference_weight)
            return y if self.bias is None else y + self.bias
        output = F.linear(scaled, self._reference_weight, None)
        return output if self.bias is None else output + self.bias

    def artifact(self):
        return {'format': FORMAT, **{name: None if t is None else t.detach().cpu()
                for name, t in self.named_buffers() if name != '_reference_weight'},
                'bias': None if self.bias is None else self.bias.detach().cpu()}


def install(wrapper, checkpoint_path, model_dir, device):
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    if checkpoint.get('kind') != 'ffn_awq_bf16_reference_v1' or checkpoint.get('contract') != CONTRACT:
        raise ValueError('Wrong BF16 AWQ checkpoint contract')
    if checkpoint['source_model_sha256'] != sha256(Path(model_dir) / 'model.pt'):
        raise ValueError('Source model hash mismatch')
    allowed = eligible(wrapper)
    if set(checkpoint['layers']) != set(allowed):
        raise ValueError('FFN quantization allowlist differs from checkpoint')
    floating = {name: value for name, value in wrapper.state_dict().items()
                if not any(name.startswith(layer + '.') for layer in allowed)}
    if set(floating) != set(checkpoint['floating_state']):
        raise ValueError('Incorrect retained floating state')
    for name, value in checkpoint['floating_state'].items():
        if value.dtype != floating[name].dtype or value.shape != floating[name].shape or not torch.isfinite(value).all():
            raise ValueError(f'Invalid retained tensor {name}')
        floating[name].copy_(value.to(device))
    for name, artifact in checkpoint['layers'].items():
        if artifact.get('format') != FORMAT:
            raise ValueError('Wrong packed format')
        layer = AwqBf16Linear(*(artifact[key].to(device) if artifact[key] is not None else None
                               for key in ('packed_weight', 'scales', 'pre_scale', 'bias')))
        if (layer.in_features, layer.out_features) != (allowed[name].in_features, allowed[name].out_features):
            raise ValueError('Wrong packed layer dimensions')
        parent, _, child = name.rpartition('.')
        setattr(wrapper.get_submodule(parent), child, layer)
    wrapper.precision_policy.update(quantized=True, integer_layers=len(allowed),
                                    execution='dequantized_BF16_reference_NOT_plugin',
                                    checkpoint_sha256=sha256(checkpoint_path))
    return wrapper


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--sample-tokens', type=int, default=512)
    p.add_argument('--alpha-steps', type=int, default=10)
    p.add_argument('--device', default='cuda:0')
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError('Use a new calibration directory')
    if min(args.sample_tokens, args.alpha_steps) < 1:
        p.error('Search counts must be positive')
    rows = [json.loads(s) for s in args.manifest.read_text().splitlines() if s.strip()]
    if not rows or any(r['split'] != 'train' for r in rows) or len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Unique nonempty train-only manifest required')
    wrapper, frontend, _ = load_source(args.model, args.device)
    selected = eligible(wrapper)
    if len(selected) != 139:
        raise ValueError(f'Expected 139 FFN candidates, got {len(selected)}')
    collectors = {name: ActivationCollector(module, len(rows), args.sample_tokens, seed=i)
                  for i, (name, module) in enumerate(selected.items())}
    try:
        with torch.inference_mode():
            for i, row in enumerate(rows):
                logits, _ = wrapper(*inputs_for(row['wav'], frontend, args.device))
                if not torch.isfinite(logits).all():
                    raise FloatingPointError('Nonfinite BF16 protected source logits')
                if (i + 1) % 32 == 0:
                    print(json.dumps({'collected_utterances': i + 1}), flush=True)
        statistics = {name: c.finish() for name, c in collectors.items()}
    finally:
        for c in collectors.values():
            c.handle.remove()
    layers, metrics = {}, []
    with torch.inference_mode():
        for i, (name, module) in enumerate(selected.items()):
            stat = statistics.pop(name)
            best = search(module, stat, args.alpha_steps)
            layer = AwqBf16Linear(best['packed_weight'], best['scales'], best['pre_scale'], module.bias)
            layers[name] = layer.artifact()
            metrics.append({'name': name, **{k: best[k] for k in ('alpha', 'mse', 'rtn_mse', 'relative_mse')},
                            'search_tokens': len(stat['samples']), 'statistic_tokens': stat['tokens']})
            if (i+1) % 16 == 0 or i+1 == len(selected):
                print(json.dumps({'searched_layers': i+1, 'total': len(selected)}), flush=True)
    floating = {n: t.detach().cpu() for n,t in wrapper.state_dict().items()
                if not any(n.startswith(name + '.') for name in selected)}
    artifact = {'kind': 'ffn_awq_bf16_reference_v1', 'contract': CONTRACT,
                'source_model_sha256': sha256(args.model / 'model.pt'),
                'calibration_manifest_sha256': sha256(args.manifest),
                'layers': layers, 'floating_state': floating}
    args.output.mkdir(parents=True)
    output = args.output / 'ffn_awq_bf16.pt'
    torch.save(artifact, output)
    report = {k:v for k,v in artifact.items() if k not in ('layers','floating_state')}
    report.update(calibration_utterances=len(rows), sample_tokens=args.sample_tokens,
                  alpha_steps=args.alpha_steps, quantized_layers=len(layers),
                  packed_checkpoint_bytes=output.stat().st_size, checkpoint_sha256=sha256(output),
                  improved_over_rtn_layers=sum(r['rtn_mse'] is not None and r['mse'] < r['rtn_mse'] for r in metrics),
                  execution='dequantized_BF16_reference_NOT_plugin', metrics=metrics)
    (args.output / 'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='metrics'},indent=2))


if __name__ == '__main__':
    main()

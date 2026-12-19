"""Run independent Torch AWQ-style INT4 weight calibration.

Produces integer weight checkpoints; CER inference uses dequantized FP16
reference kernels. This is neither ModelOpt output nor a TensorRT engine.
"""
import argparse
import json
from pathlib import Path

import torch

from local_awq import ActivationCollector, PackedInt4Linear, pack_int4, search_awq
from model_adapter import inputs_for, linear_inventory, load_model, sha256
from precision import DEFAULT_POLICY


def install_checkpoint(wrapper, checkpoint_path, model_dir, device):
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    if checkpoint.get('schema_version') != 1 or checkpoint.get('kind') != 'local_awq_packed_reference':
        raise ValueError('Expected W4A16 checkpoint; W8A16 work is archived')
    if checkpoint['model_sha256'] != sha256(Path(model_dir) / 'model.pt'):
        raise ValueError('INT4 artifact does not match source checkpoint')
    if checkpoint['policy_sha256'] != sha256(DEFAULT_POLICY):
        raise ValueError('Precision policy changed since calibration')
    eligible = {r['name'] for r in linear_inventory(wrapper) if r['awq_candidate']}
    if set(checkpoint['layers']) != eligible:
        raise ValueError('Packed layer list differs from the current eligible allowlist')
    for name, artifact in checkpoint['layers'].items():
        parent, _, child = name.rpartition('.')
        original = wrapper.get_submodule(name)
        layer = PackedInt4Linear.from_artifact(artifact, device)
        if (layer.in_features, layer.out_features) != (original.in_features, original.out_features):
            raise ValueError(f'Wrong packed shape: {name}')
        setattr(wrapper.get_submodule(parent), child, layer)
    missing, unexpected = wrapper.load_state_dict(checkpoint['floating_state'], strict=False)
    expected = {f'{name}.{key}' for name, layer in checkpoint['layers'].items()
                for key in ('packed_weight', 'scales', 'pre_scale', 'bias') if layer.get(key) is not None}
    if set(missing) != expected or unexpected:
        raise ValueError(f'Unexpected floating checkpoint mismatch: missing={missing}, unexpected={unexpected}')
    wrapper.precision_policy = {**wrapper.precision_policy,
                                'quantized': True, 'integer_layers': len(checkpoint['layers']),
                                'weight_bits': 4,
                                'execution': 'dequantize_to_FP16_reference_NOT_native_INT4',
                                'checkpoint_sha256': sha256(checkpoint_path)}
    return wrapper


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--sample-tokens', type=int, default=256)
    parser.add_argument('--alpha-steps', type=int, default=10)
    parser.add_argument('--bits', type=int, choices=[4], default=4,
                        help='INT4 only; W8A16 experiments are archived')
    args = parser.parse_args()
    if args.sample_tokens < 1 or args.alpha_steps < 1:
        parser.error('sample-tokens and alpha-steps must be positive')
    rows = [json.loads(s) for s in args.manifest.read_text().splitlines() if s.strip()]
    if not rows or any(r.get('split') != 'train' for r in rows) or len({r['id'] for r in rows}) != len(rows):
        parser.error('Calibration requires unique train-only rows')
    output = args.output / 'local_awq_packed.pt'
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite {output}; use a new output directory')
    torch.manual_seed(20261218)
    wrapper, frontend, _, _ = load_model(args.model, args.device, precision='mixed')
    inventory = linear_inventory(wrapper)
    allowed = [r['name'] for r in inventory if r['awq_candidate']]
    collectors = {name: ActivationCollector(wrapper.get_submodule(name), len(rows), args.sample_tokens, seed=i)
                  for i, name in enumerate(allowed)}
    try:
        with torch.inference_mode():
            for index, row in enumerate(rows):
                logits, _ = wrapper(*inputs_for(row['wav'], frontend, args.device))
                if not torch.isfinite(logits).all():
                    raise FloatingPointError(f'Baseline nonfinite on {row["id"]}; do not calibrate invalid activations')
                if (index + 1) % 32 == 0:
                    print(json.dumps({'stage': 'activation_collection', 'utterances': index + 1}), flush=True)
        statistics = {name: c.finish() for name, c in collectors.items()}
    finally:
        for collector in collectors.values():
            collector.handle.remove()
    layers, metrics = {}, []
    with torch.inference_mode():
        for index, name in enumerate(allowed):
            module = wrapper.get_submodule(name)
            stat = statistics.pop(name)
            best = search_awq(module, stat, alpha_steps=args.alpha_steps, bits=args.bits)
            bias = None if module.bias is None else module.bias.detach()
            layer = PackedInt4Linear(pack_int4(best['q']), best['scales'], best['pre_scale'], bias)
            layers[name] = layer.artifact()
            metrics.append({'name': name, 'alpha': best['alpha'], 'mse': best['mse'],
                            'relative_mse': best['relative_mse'], 'rtn_mse': best['rtn_mse'],
                            'statistic_tokens': stat['tokens'], 'search_tokens': len(stat['samples'])})
            if (index + 1) % 16 == 0 or index + 1 == len(allowed):
                print(json.dumps({'stage': 'awq_scale_search', 'layers': index + 1, 'total': len(allowed),
                                  'last': metrics[-1]}), flush=True)
    floating_state = {name: tensor.detach().cpu() for name, tensor in wrapper.state_dict().items()
                      if not any(name.startswith(prefix + '.') for prefix in allowed)}
    checkpoint = {'schema_version': 1,
                  'kind': 'local_awq_packed_reference',
                  'weight_bits': args.bits,
                  'model_sha256': sha256(args.model / 'model.pt'), 'policy_sha256': sha256(DEFAULT_POLICY),
                  'manifest_sha256': sha256(args.manifest), 'layers': layers, 'floating_state': floating_state}
    args.output.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, output)
    packed_bytes = sum(t.numel() * t.element_size() for layer in layers.values()
                       for t in layer.values() if torch.is_tensor(t))
    floating_bytes = sum(t.numel() * t.element_size() for t in floating_state.values())
    report = {k: v for k, v in checkpoint.items() if k not in ('layers', 'floating_state')}
    report.update({'algorithm': 'independent_awq_style_activation_channel_scale_search',
                   'execution': f'integer_weight_storage_dequantized_FP16_reference_NOT_native_INT{args.bits}',
                   'quantized_layers': len(layers), 'group_size': 128, 'alpha_steps': args.alpha_steps,
                   'calibration_utterances': len(rows), 'sample_tokens_per_layer': args.sample_tokens,
                   'packed_layer_bytes_including_scales': packed_bytes, 'floating_state_bytes': floating_bytes,
                   'checkpoint_bytes': output.stat().st_size, 'checkpoint_sha256': sha256(output),
                   'improved_over_rtn_layers': sum(r['rtn_mse'] is not None and r['mse'] < r['rtn_mse'] for r in metrics),
                   'inventory': inventory, 'layers': metrics,
                   'remaining': ['dev CER validation', 'held-out test CER after freezing policy',
                                 'TensorRT repack/plugin integration and native execution']})
    (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k not in ('inventory', 'layers')}, indent=2))


if __name__ == '__main__':
    main()

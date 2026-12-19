"""ModelOpt AWQ calibration checkpoint only; packed ONNX export is a separate gate.

This module does not copy or build the external INT4 plugin. Its dependencies
must be explicitly installed/approved before running. It is not yet validated.
"""
import argparse
import copy
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='cuda:0')
    args = p.parse_args()
    import torch
    import modelopt.torch.opt as mto
    import modelopt.torch.quantization as mtq
    from model_adapter import inputs_for, linear_inventory, load_model, sha256
    wrapper, frontend, _, _ = load_model(args.model, args.device, precision='mixed')
    # PrecisionLinear requires a validated ModelOpt conversion registration;
    # generic nn.Linear conversion must not silently skip these subclasses.
    from precision import PrecisionLinear
    if any(isinstance(module, PrecisionLinear) for module in wrapper.modules()):
        raise RuntimeError('Mixed precision baseline is ready, but ModelOpt registration for PrecisionLinear and packed INT4 export are not validated; refusing unsafe calibration')
    inventory = linear_inventory(wrapper)
    allowed = [row['name'] for row in inventory if row['awq_candidate']]
    if not allowed:
        raise RuntimeError('No eligible Linear layers')
    config = copy.deepcopy(mtq.INT4_AWQ_CFG)
    # ModelOpt versions with dictionary-style configs (e.g. 0.19).
    if not isinstance(config['quant_cfg'], dict):
        raise RuntimeError('This adapter requires dictionary-style ModelOpt quant_cfg; validate the installed version before adapting it')
    config['quant_cfg'] = {'default': {'enable': False}}
    for name in allowed:
        config['quant_cfg'][name + '.weight_quantizer'] = {
            'num_bits': 4, 'block_sizes': {-1: 128}, 'axis': None, 'enable': True,
        }
        config['quant_cfg'][name + '.input_quantizer'] = {'enable': False}
    manifest = [json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
    if not manifest or any(row.get('split') != 'train' for row in manifest):
        raise ValueError('AWQ calibration must use a nonempty train-only manifest')
    def forward_loop(model):
        with torch.no_grad():
            for row in manifest:
                model(*inputs_for(row['wav'], frontend, args.device))
    wrapper = mtq.quantize(wrapper, config, forward_loop)
    args.output.mkdir(parents=True, exist_ok=True)
    mto.save(wrapper, str(args.output / 'modelopt_awq.pt'))
    report = {'status': 'calibrated_checkpoint_NOT_packed_ONNX_or_engine',
              'algorithm': config['algorithm'], 'config': config,
              'manifest_sha256': sha256(args.manifest), 'calibration_count': len(manifest),
              'allowlist': allowed, 'inventory': inventory,
              'candidate_weight_parameters': sum(r['weight_parameters'] for r in inventory if r['awq_candidate']),
              'total_parameters': sum(p.numel() for p in wrapper.parameters()),
              'remaining_gate': 'Validate plugin shapes/repack/pre-scale and export packed INT4 graph before claiming W4A16 deployment'}
    (args.output / 'calibration.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k not in ('config', 'inventory', 'allowlist')}, indent=2))


if __name__ == '__main__':
    main()

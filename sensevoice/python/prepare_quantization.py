"""Freeze actual W4A16 candidate/protected layers without claiming quantization."""
import argparse
import json
from collections import Counter
from pathlib import Path

from model_adapter import linear_inventory, load_model, sha256
from precision import DEFAULT_POLICY, load_precision_policy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    model, _, _, _ = load_model(args.model, args.device, precision='mixed')
    rows = linear_inventory(model)
    allowed = [r for r in rows if r['awq_candidate']]
    excluded = [r for r in rows if not r['awq_candidate']]
    if not allowed:
        raise RuntimeError('No eligible W4A16 candidates')
    candidate_parameters = sum(r['weight_parameters'] for r in allowed)
    report = {
        'status': 'candidate_plan_only_NOT_quantized',
        'policy': load_precision_policy(),
        'policy_sha256': sha256(DEFAULT_POLICY),
        'model_sha256': sha256(args.model / 'model.pt'),
        'candidate_count': len(allowed),
        'excluded_count': len(excluded),
        'linear_dtype_counts': dict(Counter(r['weight_dtype'] for r in rows)),
        'candidate_weight_parameters': candidate_parameters,
        'total_parameters': sum(p.numel() for p in model.parameters()),
        'candidate_fraction_of_total_parameters': candidate_parameters / sum(p.numel() for p in model.parameters()),
        'allowlist': [r['name'] for r in allowed],
        'excluded': excluded,
        'inventory': rows,
        'execution_gates': [
            'ModelOpt conversion of PrecisionLinear must be validated',
            'AWQ pre-quant scaling and packed weight layout must match plugin',
            'TensorRT must retain FP32 sensitive paths',
            'actual quantized dev CER before held-out test evaluation',
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: report[k] for k in (
        'status', 'candidate_count', 'excluded_count', 'linear_dtype_counts',
        'candidate_weight_parameters', 'total_parameters', 'candidate_fraction_of_total_parameters')}, indent=2))


if __name__ == '__main__':
    main()

"""Trace first nonfinite module outputs on train/dev without tuning on test CER."""
import argparse
import json
from pathlib import Path

import torch
from model_adapter import inputs_for, load_model, sha256


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--precision', choices=['fp32', 'fp16', 'mixed'], required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--limit', type=int, default=8)
    args = p.parse_args()
    rows = [json.loads(s) for s in args.manifest.read_text().splitlines() if s.strip()][:args.limit]
    if args.limit < 1 or not rows or any(r.get('split') not in ('train', 'dev') for r in rows):
        p.error('Profiling requires a positive limit and a nonempty train/dev manifest')
    model, frontend, _, _ = load_model(args.model, precision=args.precision)
    events, ranges, handles = [], {}, []
    current_id = None

    def capture(name):
        def hook(module, inputs, output):
            tensors = [output] if torch.is_tensor(output) else []
            if isinstance(output, (tuple, list)):
                tensors = [x for x in output if torch.is_tensor(x)]
            for i, t in enumerate(tensors):
                if not t.is_floating_point() or not t.numel():
                    continue
                key = name if len(tensors) == 1 else f'{name}:{i}'
                # Modules such as a default-argument ReLU may be shared across
                # layers; hook operation names only for unshared named modules.
                value = t.detach().float()
                finite = torch.isfinite(value)
                count = int((~finite).sum())
                if count:
                    events.append({'id': current_id, 'module': key, 'nonfinite': count})
                maximum = float(value[finite].abs().max()) if finite.any() else 0.0
                ranges[key] = max(ranges.get(key, 0.0), maximum)
        return hook

    for name, module in model.named_modules():
        if isinstance(module, (torch.nn.Linear, torch.nn.Conv1d, torch.nn.LayerNorm)):
            handles.append(module.register_forward_hook(capture(name)))
    results = []
    try:
        with torch.inference_mode():
            for row in rows:
                current_id = row['id']
                offset = len(events)
                logits, lengths = model(*inputs_for(row['wav'], frontend))
                results.append({'id': current_id, 'logits_nonfinite': int((~torch.isfinite(logits)).sum()),
                                'first_nonfinite_operations': events[offset:offset + 3]})
    finally:
        for handle in handles:
            handle.remove()
    report = {'precision': args.precision, 'manifest_sha256': sha256(args.manifest),
              'samples': results, 'top_finite_ranges': sorted(ranges.items(), key=lambda p: p[1], reverse=True)[:20],
              'nonfinite_operation_events': len(events)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()

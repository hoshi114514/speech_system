"""Export an unquantized floating-point control graph, NOT a W4A16 model."""
import argparse
import json
from pathlib import Path

import torch
from model_adapter import export_assets, inputs_for, linear_inventory, load_model, sha256


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--precision', choices=['fp32', 'fp16', 'mixed', 'bf16'], default='mixed')
    args = p.parse_args()
    model, frontend, tokenizer, kwargs = load_model(args.model, args.device, precision=args.precision)
    sample = json.loads(args.manifest.read_text().splitlines()[0])
    inputs = inputs_for(sample['wav'], frontend, args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    assets = export_assets(args.model, args.output.parent / 'assets', frontend, kwargs)
    with torch.inference_mode():
        logits, lengths = model(*inputs)
        if not torch.isfinite(logits).all():
            raise FloatingPointError('Nonfinite sample logits; refusing to export an invalid precision baseline')
        torch.onnx.export(model, inputs, str(args.output), opset_version=17,
                          input_names=['speech', 'speech_lengths', 'language', 'textnorm'],
                          output_names=['ctc_logits', 'encoder_out_lens'],
                          dynamic_axes={'speech': {1: 'feature_frames'}, 'ctc_logits': {1: 'output_frames'}},
                          do_constant_folding=True)
    import onnx
    graph = onnx.load(str(args.output))
    onnx.checker.check_model(graph)
    report = {'precision': f'unquantized_{args.precision}_control_NOT_W4A16',
              'precision_policy': model.precision_policy, 'onnx_sha256': sha256(args.output),
              'frontend': assets, 'linear_inventory': linear_inventory(model),
              'sample_output_shape': list(logits.shape), 'sample_output_lengths': lengths.tolist(),
              'inputs': [{'name': x.name, 'elem_type': x.type.tensor_type.elem_type} for x in graph.graph.input],
              'outputs': [{'name': x.name, 'elem_type': x.type.tensor_type.elem_type} for x in graph.graph.output]}
    args.output.with_suffix('.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k not in ('linear_inventory', 'frontend')}, indent=2))


if __name__ == '__main__':
    main()

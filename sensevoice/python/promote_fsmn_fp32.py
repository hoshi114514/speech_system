"""Promote only FSMN Conv to FP32 in a uniform-BF16 attention ONNX.

AWQ FFN and all other initializers/nodes remain exact. Conv weights are exact
widenings of source BF16 values, not recovered original FP32 values.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import onnx
from promote_attention_fp32 import SCOPE, widen_tensor


def transform(source):
    model=copy.deepcopy(source)
    constants={t.name:t for t in source.graph.initializer}
    convolutions=[n for n in source.graph.node if SCOPE.match(n.name) and n.op_type=='Conv' and '/fsmn_block/' in n.name]
    if len(convolutions)!=70:raise ValueError(f'Expected 70 FSMN convs, got {len(convolutions)}')
    names={n.name for n in convolutions};added=[];nodes=[]
    for node in source.graph.node:
        if node.name not in names:
            nodes.append(copy.deepcopy(node));continue
        if len(node.input)!=2 or len(node.output)!=1:raise ValueError('Unexpected Conv contract')
        weight=constants[node.input[1]]
        new_weight=weight.name+'_fsmn_fp32'
        added.append(widen_tensor(weight,new_weight))
        c=copy.deepcopy(node)
        new_input=node.input[0]+'_fsmn_fp32_input'
        new_output=node.output[0]+'_fsmn_fp32_output'
        c.input[0]=new_input;c.input[1]=new_weight;c.output[0]=new_output
        nodes.extend([onnx.helper.make_node('Cast',[node.input[0]],[new_input],name=node.name+'_InputFP32',to=onnx.TensorProto.FLOAT),
                      c,onnx.helper.make_node('Cast',[new_output],list(node.output),name=node.name+'_OutputBF16',to=onnx.TensorProto.BFLOAT16)])
    del model.graph.node[:];model.graph.node.extend(nodes)
    used={i for n in nodes for i in n.input}
    kept=[t for t in model.graph.initializer if t.name in used]
    del model.graph.initializer[:];model.graph.initializer.extend(kept+added)
    original_plugins=[n.SerializeToString() for n in source.graph.node if n.domain=='trt.plugins']
    if original_plugins!=[n.SerializeToString() for n in model.graph.node if n.domain=='trt.plugins']:
        raise AssertionError('AWQ plugin changed')
    after={t.name:t for t in model.graph.initializer}
    for name,t in constants.items():
        if '.feed_forward.' in name and (name not in after or after[name].SerializeToString()!=t.SerializeToString()):
            raise AssertionError('AWQ FFN tensor changed')
    onnx.checker.check_model(model)
    return model,{'FSMN_convs_FP32':70,'other_attention':'BF16','AWQ_FFN':'byte_identical_INT4_BF16',
                  'conv_weight_origin':'source_BF16_values_exactly_widened_to_FP32',
                  'added_weight_payload_bytes':sum(len(t.raw_data)//2 for t in added),
                  'status':'rewritten_NOT_engine_or_CER_validated'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError('Use new output path')
    model,report=transform(onnx.load(str(a.source)))
    a.output.parent.mkdir(parents=True,exist_ok=True);onnx.save(model,str(a.output))
    report.update(source_sha256=hashlib.sha256(a.source.read_bytes()).hexdigest(),
                  output_sha256=hashlib.sha256(a.output.read_bytes()).hexdigest(),output_bytes=a.output.stat().st_size)
    a.output.with_suffix('.precision.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()

"""Score native C++ whole-utterance JSONL against fixed Chinese dev references.

For segmented streaming use a separate endpoint test; this scorer deliberately
requires exactly one segment per utterance to isolate frontend/TRT/CTC parity.
"""
import argparse
import json
from pathlib import Path

from evaluate import score
from verify_local_awq import read_rows
from model_adapter import sha256


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--native-results',type=Path,required=True)
    p.add_argument('--reference-results',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    manifest=read_rows(args.manifest)
    native=read_rows(args.native_results)
    reference=read_rows(args.reference_results)
    a={r['id']:r for r in native};b={r['id']:r for r in reference}
    ids={r['id'] for r in manifest}
    if ids!=set(a) or ids!=set(b):raise ValueError('Native/reference IDs differ from manifest')
    results=[]
    for row in manifest:
        item=a[row['id']]
        if item['segment']!=0 or not isinstance(item['text'],str):
            raise ValueError('Expected single whole-utterance result')
        results.append({'id':row['id'],'reference':row['text'],'text':item['text']})
    report={**score(results),'scope':'native_CXX_whole_utterance_accuracy_NOT_streaming_CER',
            'manifest_sha256':sha256(args.manifest),'native_results_sha256':sha256(args.native_results),
            'reference_results_sha256':sha256(args.reference_results),
            'utterances_with_different_token_sequences':sum(a[i]['token_ids']!=b[i]['token_ids'] for i in ids)}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()

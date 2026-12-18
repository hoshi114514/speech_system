#!/usr/bin/env python3
"""Flatten the known duplicated model layout. Dry-run by default; --apply after review."""
import argparse
import json
from pathlib import Path
import shutil

from artifacts import ROOT, digest


def migrate(model, apply=False):
    model = model.resolve()
    evidence_dir = ROOT / 'logs/layout-flatten'
    old_manifest = model / 'engines/fresh-artifacts.json'
    manifest = json.loads(old_manifest.read_text())
    config = json.loads((ROOT / 'config/runtime.json').read_text())
    moves = [('native/reference', 'reference'),
             ('engines/native/edge/tokenizer.json', 'tokenizer.json'),
             ('engines/native/edge/llm.engine', 'engines/edge/llm.engine'),
             ('engines/native/edge/config.json', 'engines/edge/config.json'),
             ('engines/native/flow/flow.encoder.bf16.engine', 'engines/flow/flow.encoder.bf16.engine'),
             ('engines/native/flow/meanflow.estimator.bf16.engine', 'engines/flow/meanflow.estimator.bf16.engine'),
             ('engines/native/hift/hift_cached_fp32.engine', 'engines/hift/hift_cached_fp32.engine')]
    duplicates = [('engines/cosyvoice_edge_aux.bin', 'cosyvoice_edge_aux.bin'),
                  ('engines/cosyvoice_edge_aux.json', 'cosyvoice_edge_aux.json'),
                  ('engines/native/reference/voice.bin', 'native/reference/voice.bin'),
                  ('engines/native/reference/voice.json', 'native/reference/voice.json')]
    duplicates += [('engines/native/edge/' + n, 'onnx/edge/llm/' + n)
                   for n in ('embedding.safetensors', 'processed_chat_template.json', 'tokenizer_config.json')]
    if evidence_dir.exists() or (model / 'fresh-artifacts.json').exists():
        raise FileExistsError('Migration already started/completed; inspect logs/layout-flatten and model evidence')
    for source, destination in moves:
        if not (model / source).exists() or (model / source).is_symlink():
            raise FileNotFoundError(model / source)
        if (model / destination).exists():
            raise FileExistsError(model / destination)
    for duplicate, canonical in duplicates:
        if (model / duplicate).is_symlink() or digest(model / duplicate) != digest(model / canonical):
            raise RuntimeError(f'Duplicate is not identical; refusing removal: {duplicate}')
    if digest(model / 'engines/native/edge/tokenizer.json') != digest(model / 'onnx/edge/llm/tokenizer.json'):
        raise RuntimeError('Tokenizer input/output mismatch')
    for key, sha in {**manifest['engines'], **manifest['resources']}.items():
        old_path = config['files'][key]
        for source, destination in moves:
            if old_path == destination or old_path.startswith(destination + '/'):
                old_path = source + old_path[len(destination):]
                break
        if digest(model / old_path) != sha:
            raise RuntimeError(f'Existing artifact does not match original manifest: {key}')
    link = model / 'engines/native/hift/hift_cached.onnx'
    if not link.is_symlink() or link.resolve() != (model / 'onnx/hift/hift_cached.onnx').resolve():
        raise RuntimeError(f'Unexpected HiFT link: {link}')
    original_inputs = dict(manifest['inputs'])
    for path, sha in original_inputs.items():
        if digest(path) != sha:
            raise RuntimeError(f'Original input changed: {path}')
    assets_path = model / 'source-assets.json'
    assets = json.loads(assets_path.read_text())
    for item in assets['files']:
        if digest(model / item['path']) != item['sha256']:
            raise RuntimeError(f'Source asset changed: {item["path"]}')
    sidecars = list((model / 'engines/native').glob('*/*.build.json'))
    allowed = {source for source, _ in moves if source.startswith('engines/')}
    allowed.update(duplicate for duplicate, _ in duplicates)
    allowed.add('engines/native/hift/hift_cached.onnx')
    allowed.add('engines/fresh-artifacts.json')
    allowed.update(str(path.relative_to(model)) for path in sidecars)
    for path in (model / 'engines').rglob('*'):
        relative = str(path.relative_to(model))
        if path.is_symlink() or path.is_file():
            if relative not in allowed and not relative.startswith('engines/logs/'):
                raise RuntimeError(f'Unexpected file before migration; nothing changed: {path}')
    if not (model / 'engines/logs').is_dir():
        raise FileNotFoundError(model / 'engines/logs')
    print(json.dumps({'apply': apply, 'model': str(model), 'moves': moves,
                      'remove_only_identical_duplicates': duplicates,
                      'remove_source_link_only': str(link), 'preserve_logs_at': str(evidence_dir),
                      'unchanged_engine_build_id': manifest['build_id']}, indent=2))
    if not apply:
        return
    # All hashes/targets checked before mutation. Keep original provenance verbatim in code logs.
    evidence_dir.mkdir(parents=True)
    shutil.copy2(old_manifest, evidence_dir / 'fresh-artifacts.original.json')
    shutil.copy2(assets_path, evidence_dir / 'source-assets.original.json')
    for duplicate, _ in duplicates:
        (model / duplicate).unlink()
    link.unlink()
    for source, destination in moves:
        target = model / destination
        target.parent.mkdir(parents=True, exist_ok=True)
        (model / source).rename(target)
    for path in sidecars:
        path.rename(evidence_dir / path.name)
    (model / 'engines/logs').rename(evidence_dir / 'engine-logs')
    for path in sorted((model / 'engines/native').rglob('*'), reverse=True):
        if path.is_dir():
            path.rmdir()  # Unexpected files prevent cleanup, never recursively deleted.
    (model / 'engines/native').rmdir()
    (model / 'native').rmdir()
    for item in assets['files']:
        item['path'] = item['path'].replace('native/reference/', 'reference/')
    tokenizer = model / 'tokenizer.json'
    assets['files'].append({'path': 'tokenizer.json', 'bytes': tokenizer.stat().st_size,
                            'sha256': digest(tokenizer)})
    assets_path.write_text(json.dumps(assets, indent=2) + '\n')
    manifest['inputs'] = {p.replace(str(model / 'native/reference') + '/', str(model / 'reference') + '/'): sha
                          for p, sha in original_inputs.items()}
    manifest['paths'] = config['files']
    manifest['layout_migration'] = {'original_manifest': str(evidence_dir / 'fresh-artifacts.original.json'),
                                     'original_manifest_sha256': digest(old_manifest),
                                     'note': 'Path-only relocation. Original build_id/engine hashes retained; not a rebuild.'}
    with (model / 'fresh-artifacts.json').open('x') as stream:
        stream.write(json.dumps(manifest, indent=2) + '\n')
    old_manifest.unlink()
    for key, sha in {**manifest['engines'], **manifest['resources']}.items():
        if digest(model / config['files'][key]) != sha:
            raise RuntimeError(f'Post-migration hash mismatch: {key}')
    print('Layout flattened; all four engine/resource hashes unchanged. Source build-manifest gate still applies.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-root', type=Path, default=ROOT.parent / 'models/cosyvoice')
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    migrate(args.model_root, args.apply)

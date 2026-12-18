#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only path/provenance guards; NOT evidence that engines or CUDA work."""
import ast
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import artifacts
import rebuild_engines

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('native_runtime_config', ROOT / 'runtime_config.py')
runtime_config = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runtime_config)


class PipelineGuards(unittest.TestCase):
    def test_sdk_only_excludes_unused_googletest_head(self):
        status = (' f71a0342a464b8580ac8573e4349086a631c3992 3rdParty/NVTX\n'
                  '+784e0bed096412f1ce2e623283478ad0019411a8 3rdParty/googletest\n'
                  ' 22db828de4e24818599931dca17e0f111e1e895f 3rdParty/nlohmannJson\n')
        data = artifacts.validate_sdk_state(artifacts.PIN, ' M 3rdParty/googletest\n', status)
        self.assertTrue(data['sdk_dirty'])
        self.assertFalse(data['excluded_submodules'][0]['used'])
        self.assertEqual(data['excluded_submodules'][0]['actual_commit'], '784e0bed096412f1ce2e623283478ad0019411a8')
        for dirty in (' M cpp/runtime/streaming.cpp\n', ' m 3rdParty/googletest\n', '?? extra.cpp\n', ' M 3rdParty/NVTX\n'):
            with self.assertRaises(RuntimeError):
                artifacts.validate_sdk_state(artifacts.PIN, dirty, status)
        with self.assertRaises(RuntimeError):
            artifacts.validate_sdk_state(artifacts.PIN, '', status.replace(' f71a034', '+f71a034'))
        with self.assertRaises(RuntimeError):
            artifacts.validate_sdk_state(artifacts.PIN, '', status.replace(' 22db828', '-22db828'))
        with self.assertRaises(RuntimeError):
            artifacts.validate_sdk_state('wrong', '', status)

    def test_python_syntax(self):
        for p in [*ROOT.glob('*.py'), *ROOT.joinpath('tools').glob('*.py')]:
            ast.parse(p.read_text(), filename=str(p))

    def test_builders_never_import_torch_or_exporters(self):
        for name in ('build_onnx.py', 'rebuild_engines.py', 'artifacts.py'):
            module = ast.parse((ROOT / 'tools' / name).read_text())
            imports = []
            for node in ast.walk(module):
                if isinstance(node, ast.Import):
                    imports.extend(x.name for x in node.names)
                elif isinstance(node, ast.ImportFrom):
                    imports.append(node.module or '')
            self.assertFalse(any(x.startswith(('torch', 'cosyvoice', 'hift_export', 'hyperpyyaml')) for x in imports))

    def test_paths_use_code_child_and_bundle_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp)
            root = bundle / 'cosyvoice'
            (root / 'config').mkdir(parents=True)
            model = bundle / 'models/cosyvoice'
            model.mkdir(parents=True)
            (model / 'file').write_bytes(b'resource')
            (root / 'plugin.so').write_bytes(b'plugin')
            config = root / 'config/runtime.json'
            data = {'model_dir': '../../models/cosyvoice',
                    'files': {'aux_bin': 'file'}, 'plugin': 'plugin.so'}
            config.write_text(json.dumps(data))
            with patch.object(runtime_config, 'ROOT', root), patch.object(runtime_config, 'verify_model') as verify:
                with patch.dict(os.environ, {}, clear=True):
                    files = runtime_config.check_config(config)
                self.assertEqual(files['aux_bin'], str(model / 'file'))
                self.assertEqual(files['plugin'], str(root / 'plugin.so'))
                verify.assert_called_once()
                for override in (str(model), '../../models/cosyvoice'):
                    with patch.dict(os.environ, {'COSYVOICE_MODEL_DIR': override, 'EDGELLM_PLUGIN_PATH': '/old/plugin.so'}, clear=True):
                        files = runtime_config.check_config(config)
                        self.assertEqual(files['aux_bin'], str(model / 'file'))
                        self.assertEqual(files['plugin'], str(root / 'plugin.so'))
                # Omitted/empty model_dir defaults to the same bundle sibling.
                del data['model_dir']
                config.write_text(json.dumps(data))
                with patch.dict(os.environ, {}, clear=True):
                    self.assertEqual(runtime_config.check_config(config)['aux_bin'], str(model / 'file'))

    def test_checked_in_config_points_outside_code(self):
        config = ROOT / 'config/runtime.json'
        data = json.loads(config.read_text())
        self.assertEqual((config.parent / data['model_dir']).resolve(),
                         ROOT.parent / 'models/cosyvoice')
        self.assertEqual(ROOT / data['plugin'], ROOT / 'build/lib/libNvInfer_edgellm_plugin.so')

    def test_engine_output_default_and_existing_protection(self):
        args = ['--edge-onnx-dir', 'edge', '--flow-onnx-dir', 'flow',
                '--hift-onnx', 'hift.onnx', '--resources', 'resources']
        self.assertEqual(rebuild_engines.parse_args([]).output, ROOT.parent / 'models/cosyvoice/engines')
        self.assertEqual(rebuild_engines.parse_args(args).output, Path('resources/engines'))
        with tempfile.TemporaryDirectory() as tmp:
            with patch('sys.argv', ['rebuild_engines.py', *args, '--output', tmp]):
                with self.assertRaises(ValueError):
                    rebuild_engines.main()

    def test_rebuild_overwrites_outputs_without_runtime_manifest(self):
        import types
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'code'
            model = Path(tmp) / 'model'
            (root / 'build/bin').mkdir(parents=True)
            (root / 'build/lib').mkdir()
            (root / 'config').mkdir()
            (root / 'build/bin/llm_build').write_bytes(b'builder')
            (root / 'build/lib/libNvInfer_edgellm_plugin.so').write_bytes(b'plugin')
            paths = {'aux_bin': 'aux.bin', 'aux_json': 'aux.json',
                     'voice_bin': 'reference/voice.bin', 'voice_json': 'reference/voice.json',
                     'tokenizer': 'tokenizer.json', 'hift_onnx': 'onnx/hift/hift_cached.onnx',
                     'edge_engine': 'engines/edge/llm.engine', 'edge_config': 'engines/edge/config.json',
                     'flow_encoder': 'engines/flow/flow.encoder.bf16.engine',
                     'flow_estimator': 'engines/flow/meanflow.estimator.bf16.engine',
                     'hift_engine': 'engines/hift/hift_cached_fp32.engine'}
            for name in [*paths.values(), 'onnx/edge/llm/model.onnx',
                         'onnx/edge/llm/config.json', 'onnx/edge/llm/tokenizer.json',
                         'onnx/flow/flow_encoder_bf16.onnx', 'onnx/flow/meanflow_estimator_bf16.onnx']:
                p = model / name
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b'old')
            (root / 'config/runtime.json').write_text(json.dumps({'files': paths}))
            marker = model / 'fresh-artifacts.json'
            calls = []
            def run(command, **kwargs):
                self.assertFalse(marker.exists(), 'Old completion marker must be invalidated')
                calls.append(command)
                if '--engineDir' in command:
                    staging = Path(command[command.index('--engineDir') + 1])
                    (staging / 'llm.engine').write_bytes(b'new')
                    (staging / 'config.json').write_bytes(b'new config')
                else:
                    engine = Path(command[command.index('--output') + 1])
                    engine.write_bytes(b'new')
                    engine.with_suffix('.build.json').write_text('{}')
            fake_onnx = types.SimpleNamespace(checker=types.SimpleNamespace(check_model=lambda p: None))
            for _ in range(2):
                marker.write_text('{"old": true}')
                with patch.object(rebuild_engines, 'ROOT', root), \
                        patch('sys.argv', ['rebuild_engines.py', '--model-root', str(model)]), \
                        patch.dict('sys.modules', {'onnx': fake_onnx}), \
                        patch.object(rebuild_engines.subprocess, 'run', side_effect=run):
                    rebuild_engines.main()
                for name in artifacts.ENGINES:
                    self.assertEqual((model / paths[name]).read_bytes(), b'new')
                self.assertIn('plugin_sha256', json.loads(marker.read_text()))
                self.assertFalse((root / 'build/manifest.json').exists())
            self.assertEqual(len(calls), 8)
            self.assertEqual((model / 'aux.bin').read_bytes(), b'old')
            # A failed stage must not leave the old all-complete record in place.
            with patch.object(rebuild_engines, 'ROOT', root), \
                    patch('sys.argv', ['rebuild_engines.py', '--model-root', str(model)]), \
                    patch.dict('sys.modules', {'onnx': fake_onnx}), \
                    patch.object(rebuild_engines.subprocess, 'run', side_effect=RuntimeError('build failed')):
                with self.assertRaises(RuntimeError):
                    rebuild_engines.main()
            self.assertFalse(marker.exists())

    def test_flat_runtime_files(self):
        files = json.loads((ROOT / 'config/runtime.json').read_text())['files']
        self.assertFalse(any('native/' in name for name in files.values()))
        self.assertEqual(files['tokenizer'], 'tokenizer.json')
        self.assertEqual(files['voice_bin'], 'reference/voice.bin')
        self.assertEqual(files['hift_onnx'], 'onnx/hift/hift_cached.onnx')
        for key in (*artifacts.ENGINES, 'edge_config'):
            self.assertTrue(files[key].startswith('engines/'))
        for key in ('aux_bin', 'aux_json', 'voice_bin', 'voice_json', 'tokenizer', 'hift_onnx'):
            self.assertFalse(files[key].startswith('engines/'))

    def test_edge_publication_removes_only_identical_builder_copies(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            staging, output, source = (root / n for n in ('staging', 'output', 'source'))
            for path in (staging, output, source):
                path.mkdir()
            for name in ('llm.engine', 'config.json', 'tokenizer.json', 'embedding.safetensors'):
                (staging / name).write_bytes(name.encode())
            for name in ('tokenizer.json', 'embedding.safetensors'):
                (source / name).write_bytes(name.encode())
            (staging / 'embedding.safetensors').write_bytes(b'changed')
            with self.assertRaises(RuntimeError):
                rebuild_engines.publish_edge(staging, output, source)
            self.assertFalse(list(output.iterdir()))
            (staging / 'embedding.safetensors').write_bytes(b'embedding.safetensors')
            rebuild_engines.publish_edge(staging, output, source)
            self.assertEqual({p.name for p in output.iterdir()}, {'llm.engine', 'config.json'})
            self.assertTrue((source / 'embedding.safetensors').exists())
            self.assertFalse(staging.exists())

    def test_entrypoints_resolve_code_not_bundle(self):
        # Inspect roots without importing server/GPU dependencies or running workers.
        for name, symbol in (('tools/check_live.py', 'P'), ('tools/native_smoke.py', 'ROOT'),
                             ('tools/infer.py', 'ROOT'), ('server.py', 'ROOT')):
            path = ROOT / name
            tree = ast.parse(path.read_text())
            assignment = next(node for node in tree.body if isinstance(node, ast.Assign)
                              and any(isinstance(target, ast.Name) and target.id == symbol
                                      for target in node.targets))
            expression = ast.Expression(assignment.value)
            self.assertEqual(eval(compile(expression, str(path), 'eval'),
                                  {'Path': Path, '__file__': str(path)}), ROOT)

    def test_missing_resource_is_not_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'config.json'
            path.write_text(json.dumps({'model_dir': '.', 'files': {'edge_engine': 'absent.engine'}, 'plugin': 'absent.so'}))
            with patch.dict(os.environ, {}, clear=True), self.assertRaises(FileNotFoundError):
                runtime_config.check_config(path)

    def test_model_engine_and_plugin_tampering_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / 'model'
            model.mkdir()
            files = {}
            for name in (*artifacts.ENGINES, 'plugin', 'aux_bin'):
                p = model / name
                p.write_bytes(name.encode())
                files[name] = str(p)
            manifest = {'build_id': 'older-runtime-build',
                        'plugin_sha256': artifacts.digest(files['plugin']),
                        'engines': {k: artifacts.digest(files[k]) for k in artifacts.ENGINES},
                        'resources': {'aux_bin': artifacts.digest(files['aux_bin'])}}
            (model / 'fresh-artifacts.json').write_text(json.dumps(manifest))
            build = {'build_id': 'new-build', 'artifacts': {'lib/libNvInfer_edgellm_plugin.so': artifacts.digest(files['plugin'])}}
            with patch.object(artifacts, 'build_manifest', return_value=build):
                artifacts.verify_model(model, files)
                p = Path(files['edge_engine'])
                p.write_bytes(b'old engine')
                with self.assertRaises(RuntimeError):
                    artifacts.verify_model(model, files)
                p.write_bytes(b'edge_engine')
                Path(files['plugin']).write_bytes(b'old plugin')
                with self.assertRaises(RuntimeError):
                    artifacts.verify_model(model, files)

    def test_build_source_and_binary_tampering_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'build').mkdir()
            (root / 'build/worker').write_bytes(b'new binary')
            data = {'sdk_commit': artifacts.PIN, 'sources': {'x': 'new'},
                    'artifacts': {'worker': artifacts.digest(root / 'build/worker')}}
            (root / 'build/manifest.json').write_text(json.dumps(data))
            with patch.object(artifacts, 'ROOT', root), patch.object(artifacts, 'source_hashes', return_value={'x': 'new'}):
                artifacts.build_manifest()
                (root / 'build/worker').write_bytes(b'old binary')
                with self.assertRaises(RuntimeError):
                    artifacts.build_manifest()
            (root / 'build/worker').write_bytes(b'new binary')
            with patch.object(artifacts, 'ROOT', root), patch.object(artifacts, 'source_hashes', return_value={'x': 'edited'}):
                # Tooling/config edits alone must not demand engine rebuilding.
                artifacts.build_manifest()


if __name__ == '__main__':
    unittest.main(verbosity=2)

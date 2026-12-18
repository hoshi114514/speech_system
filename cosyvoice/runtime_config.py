# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Validate component-relative paths and the complete fresh build/engine chain."""
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'tools'))
from artifacts import verify_model


def check_config(path):
    path = Path(path).resolve()
    cfg = json.loads(path.read_text())
    configured = os.environ.get('COSYVOICE_MODEL_DIR', cfg.get('model_dir', ''))
    # Code lives in <bundle>/cosyvoice; models are its sibling, not code assets.
    model = Path(configured).expanduser() if configured else ROOT.parent / 'models/cosyvoice'
    if not model.is_absolute():
        model = path.parent / model
    model = model.resolve()
    files = {k: str(model / v) for k, v in cfg['files'].items()}
    plugin = Path(cfg['plugin'])
    if not plugin.is_absolute():
        plugin = ROOT / plugin
    files['plugin'] = str(plugin)
    for key, value in files.items():
        if not Path(value).is_file() or not Path(value).stat().st_size:
            raise FileNotFoundError(f'{key}: {value}')
    verify_model(model, files)
    return files

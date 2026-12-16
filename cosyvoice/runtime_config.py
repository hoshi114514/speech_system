"""Formal package path validation; no model libraries imported online."""
import json, os
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
CONFIG_DIR=Path(__file__).resolve().parent/'config'
def check_config(path):
    cfg=json.loads(Path(path).read_text())
    configured_model=os.environ.get('COSYVOICE_MODEL_DIR',cfg.get('model_dir',''))
    if not configured_model: raise ValueError('Set COSYVOICE_MODEL_DIR or model_dir in runtime.json')
    model=Path(configured_model)
    if not model.is_absolute(): model=CONFIG_DIR/model
    files={k:str(model/v) for k,v in cfg['files'].items()}
    plugin=Path(os.environ.get('EDGELLM_PLUGIN_PATH',cfg['plugin']))
    if not plugin.is_absolute(): plugin=Path(__file__).resolve().parent/plugin
    files['plugin']=str(plugin)
    for key,value in files.items():
        if not Path(value).is_file() or Path(value).stat().st_size==0:
            raise FileNotFoundError(f'{key}: {value}')
    return files

"""Capture the exact baseline/deployment environment without changing it."""
import argparse
import hashlib
import importlib.metadata
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    names = ['torch', 'torchaudio', 'funasr', 'onnx', 'numpy', 'sentencepiece', 'nvidia-modelopt', 'tensorrt-cu12']
    packages = {}
    for name in names:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    commands = {}
    for command in [['nvidia-smi'], ['nvcc', '--version'], ['cmake', '--version'], ['g++', '--version']]:
        if shutil.which(command[0]):
            result = subprocess.run(command, capture_output=True, text=True)
            commands[command[0]] = {'returncode': result.returncode, 'stdout': result.stdout, 'stderr': result.stderr}
    report = {'platform': platform.platform(), 'machine': platform.machine(), 'python': sys.version,
              'executable': sys.executable, 'packages': packages, 'commands': commands}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'commands'}, indent=2))


if __name__ == '__main__':
    main()

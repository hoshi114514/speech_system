#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Run actual WS smoke on a free loopback port; clean up only our own process group."""
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import threading

P = Path(__file__).resolve().parents[1]


def main():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', int(os.environ.get('TTS_PORT', '0'))))
        port = sock.getsockname()[1]
    env = {**os.environ, 'TTS_PORT': str(port), 'TTS_URI': f'ws://127.0.0.1:{port}/tts'}
    (P / 'build').mkdir(exist_ok=True)
    ready = threading.Event()
    worker_pids = []
    server = None
    thread = None
    log = (P / 'build/smoke-server.log').open('w')
    try:
        # Do not load a second copy of LLM alongside the persistent workers.
        subprocess.run([sys.executable, str(P / 'tools/native_smoke.py')], env=env, check=True, timeout=120)
        server = subprocess.Popen([sys.executable, str(P / 'server.py')], env=env,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, start_new_session=True)

        def drain():
            for line in server.stdout:
                log.write(line)
                log.flush()
                if line.startswith('{'):
                    try:
                        value = json.loads(line)
                        if value.get('global_ready'):
                            worker_pids.extend(x['pid'] for x in value['workers'].values())
                    except (ValueError, KeyError):
                        pass
                if 'Listening ws://' in line:
                    ready.set()
            ready.set()  # Wake immediately on failure, not a 100-second blind wait.

        thread = threading.Thread(target=drain, daemon=True)
        thread.start()
        if not ready.wait(100):
            raise TimeoutError('Startup deadline; inspect build/smoke-server.log')
        if server.poll() is not None or not worker_pids:
            raise RuntimeError('Server startup failed; inspect build/smoke-server.log')
        print(f'Testing owned server pid={server.pid} port={port}', flush=True)
        subprocess.run([sys.executable, str(P / 'tools/smoke.py')], env=env, check=True, timeout=240)
        result = json.loads((P / 'results/smoke.json').read_text())
        if {x['pid'] for x in result['workers'].values()} != set(worker_pids):
            raise RuntimeError('Worker identity changed')
    finally:
        if server is not None:
            # Session was created by us, so neither signal can target a user service.
            try:
                server.terminate()
            except ProcessLookupError:
                pass
            try:
                server.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(server.pid, signal.SIGKILL)
                server.wait(timeout=5)
            if any(Path(f'/proc/{pid}').exists() for pid in worker_pids):
                try:
                    os.killpg(server.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            if thread:
                thread.join(timeout=5)
            server.stdout.close()
            print('Owned server stopped:', server.pid, 'exit', server.returncode, flush=True)
        log.close()
        alive = [pid for pid in worker_pids if Path(f'/proc/{pid}').exists()]
        print('Owned workers still alive:', alive, flush=True)
        if alive:
            raise RuntimeError('Owned worker cleanup incomplete')


if __name__ == '__main__':
    main()

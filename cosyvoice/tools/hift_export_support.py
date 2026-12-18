#!/usr/bin/env python3
"""Isolated, actual-weight offline HiFT export experiment (no production changes)."""
import argparse
import hashlib
from io import StringIO
import json
import os
from pathlib import Path
import resource
import sys
import time
import traceback

# Development-only exporter: source repository is explicit, not an installed runtime dependency.
if not os.environ.get('COSYVOICE_DEV_REPO'):
    raise RuntimeError('Offline export requires COSYVOICE_DEV_REPO pointing to the full development repository')
ROOT = Path(os.environ['COSYVOICE_DEV_REPO']).expanduser().resolve()
OUT = Path(os.environ.get('COSYVOICE_MODEL_DIR', ROOT/'pretrain_models/CosyVoice2-0.5B-MeanFlow-W4A16-DSpark3'))/'native/hift'
MODEL = Path(os.environ.get('COSYVOICE_MODEL_DIR', ROOT/'pretrain_models/CosyVoice2-0.5B-MeanFlow-W4A16-DSpark3'))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'third_party/Matcha-TTS'))
import numpy as np
import torch
import torch.nn.functional as F
from hyperpyyaml import load_hyperpyyaml, resolve_references
from ruamel.yaml import YAML
import onnx
import tensorrt as trt


def dump(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=2) + '\n')


def load_model():
    assert (MODEL / 'hift.pt').is_file(), 'Required actual HiFT weights missing'
    with (MODEL / 'cosyvoice2.yaml').open() as f:
        resolved = resolve_references(f)
    yaml = YAML()
    cfg = yaml.load(resolved)
    stream = StringIO()
    yaml.dump({'hift': cfg['hift']}, stream)
    stream.seek(0)
    model = load_hyperpyyaml(stream)['hift']
    weights = torch.load(MODEL / 'hift.pt', map_location='cpu', weights_only=True)
    model.load_state_dict({k.removeprefix('generator.'): v for k, v in weights.items()}, strict=True)
    model = model.cuda().eval()
    print('Loaded strictly:', type(model).__name__, sum(p.numel() for p in model.parameters()), flush=True)
    return model


class PortableTransforms(torch.nn.Module):
    """Exact centered Hann STFT / real inverse DFT + overlap-add normalization."""
    def __init__(self, model):
        super().__init__()
        self.n = n = model.istft_params['n_fft']
        self.hop = model.istft_params['hop_len']
        window = model.stft_window.float()
        # FFT of sample-basis vectors gives exact torch FFT convention.
        dft = torch.fft.rfft(torch.eye(n), dim=-1).T
        stft_basis = torch.cat((dft.real, dft.imag), 0) * window[None, :]
        spectrum_basis = torch.eye(n // 2 + 1, dtype=torch.complex64)
        inverse_real = torch.fft.irfft(spectrum_basis, n=n, dim=-1)
        inverse_imag = torch.fft.irfft(1j * spectrum_basis, n=n, dim=-1)
        inverse_basis = torch.cat((inverse_real, inverse_imag), 0) * window[None, :]
        self.register_buffer('analysis', stft_basis[:, None, :])
        self.register_buffer('synthesis', inverse_basis[:, None, :])
        self.register_buffer('window_squared', window.square()[None, None, :])

    def stft(self, x):
        padded = F.pad(x[:, None], (self.n // 2, self.n // 2), mode='reflect')
        z = F.conv1d(padded, self.analysis, stride=self.hop)
        return z[:, :self.n // 2 + 1], z[:, self.n // 2 + 1:]

    def istft(self, magnitude, phase):
        magnitude = magnitude.clamp(max=100)
        z = torch.cat((magnitude * phase.cos(), magnitude * phase.sin()), dim=1)
        y = F.conv_transpose1d(z, self.synthesis, stride=self.hop)
        envelope = F.conv_transpose1d(torch.ones_like(z[:, :1]), self.window_squared, stride=self.hop)
        # Centered torch.istft(length=None) removes n_fft/2 from each end.
        y = y[:, 0, self.n // 2:-self.n // 2]
        envelope = envelope[:, 0, self.n // 2:-self.n // 2]
        return y / envelope


from types import SimpleNamespace
base=SimpleNamespace(PortableTransforms=PortableTransforms, np=np, load_model=load_model)
class FullHiFT(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.transforms = base.PortableTransforms(model).cuda()
        self.register_buffer('harmonics', torch.arange(1, 10, device='cuda', dtype=torch.float32)[None, None])
        self.scale = int(model.m_source.l_sin_gen.upsample_scale)
        assert self.scale == 480
        assert not model.m_source.causal and not model.m_source.l_sin_gen.causal
        assert not model.m_source.l_sin_gen.flag_for_pulse

    def source(self, f0, phase_random, noise_random):
        sg = self.model.m_source.l_sin_gen
        f0_samples = self.model.f0_upsamp(f0[:, None]).transpose(1, 2)
        rad = torch.remainder(f0_samples * self.harmonics / sg.sampling_rate, 1)
        # Match native random phase, including zero fundamental. No source/F0 inputs.
        initial = torch.cat((phase_random[:, :1] * 0, phase_random[:, 1:]), dim=1)
        rad = torch.cat((rad[:, :1] + initial[:, None], rad[:, 1:]), dim=1)
        # Native downsample samples the middle of each 480-sample constant F0
        # block, never the initial phase at sample0. Replace scaled Resize with
        # exact integer-index Gather to avoid floating output-size rounding.
        centers = torch.arange(f0.shape[1], device=f0.device) * self.scale + self.scale // 2 - 1
        rad = (rad[:, centers] + rad[:, centers + 1]) * 0.5
        phase = torch.cumsum(rad, dim=1) * (2 * base.np.pi)
        phase = F.interpolate(phase.transpose(1, 2) * self.scale, scale_factor=self.scale, mode='linear').transpose(1, 2)
        uv = (f0_samples > sg.voiced_threshold).float()
        amplitude = uv * sg.noise_std + (1 - uv) * sg.sine_amp / 3
        sine = torch.sin(phase) * sg.sine_amp * uv + amplitude * noise_random
        source = self.model.m_source.l_tanh(self.model.m_source.l_linear(sine)).transpose(1, 2)
        return source

    def forward(self, mel, phase_random, noise_random):
        f0 = self.model.f0_predictor(mel)
        source = self.source(f0, phase_random, noise_random)
        # Only transform implementation changes; all native trained decoder layers retained.
        native_stft, native_istft = self.model._stft, self.model._istft
        self.model._stft, self.model._istft = self.transforms.stft, self.transforms.istft
        waveform = self.model.decode(mel, source)
        self.model._stft, self.model._istft = native_stft, native_istft
        return waveform, f0, source


def fixture(model, frames):
    torch.manual_seed(700+frames)
    mel=(torch.randn(1,80,frames,device='cuda')*1.4-5).contiguous()
    # Capture actual native RNG draws, not a substitute source implementation.
    draws = []
    original_rand, original_randn = torch.rand, torch.randn_like
    def capture_rand(*args, **kwargs):
        value = original_rand(*args, **kwargs)
        draws.append(('uniform_phase', value.clone()))
        return value
    def capture_randn(*args, **kwargs):
        value = original_randn(*args, **kwargs)
        draws.append(('normal_noise', value.clone()))
        return value
    torch.manual_seed(12345)
    torch.rand, torch.randn_like = capture_rand, capture_randn
    try:
        waveform, source = model.inference(mel)
    finally:
        torch.rand, torch.randn_like = original_rand, original_randn
    assert [x[0] for x in draws] == ['uniform_phase', 'normal_noise', 'normal_noise'], [x[0] for x in draws]
    phase, noise = draws[0][1].contiguous(), draws[1][1].contiguous()
    assert phase.shape == (1, 9) and noise.shape == (1, frames * 480, 9)
    return (mel, phase, noise), (waveform, model.f0_predictor(mel), source)


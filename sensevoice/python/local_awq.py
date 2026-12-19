"""Independent activation-aware INT4 weight quantization using existing Torch only.

Packed format here is plain signed two's-complement nibbles along K (low nibble
first), NOT the external TensorRT plugin's swizzled layout. Reference execution
unpacks/dequantizes weights for FP16 F.linear: this verifies accuracy, not native
INT4 speed or TensorRT interoperability. No third-party quantizer is imported.
"""
import torch
from torch import nn
from torch.nn import functional as F


FORMAT = 'sensevoice_signed_int4_k_low_nibble_first_v1'


def pack_int4(q):
    if q.ndim != 2 or q.shape[1] % 2:
        raise ValueError('Expected even K and a rank-2 integer tensor')
    if q.is_floating_point() or q.dtype == torch.bool:
        raise ValueError('pack_int4 requires integer codes')
    if q.numel() == 0 or (q < -8).any() or (q > 7).any():
        raise ValueError('INT4 codes must be in [-8,7] and nonempty')
    nibble = q.to(torch.int16) & 15
    return (nibble[:, 0::2] | (nibble[:, 1::2] << 4)).to(torch.uint8)


def unpack_int4(packed):
    if packed.ndim != 2 or packed.dtype != torch.uint8:
        raise ValueError('Expected packed uint8[N,K/2]')
    nibbles = torch.stack((packed & 15, packed >> 4), dim=-1).reshape(packed.size(0), -1)
    return ((nibbles.to(torch.int16) + 8) % 16 - 8).to(torch.int8)


def group_quantize(weight, group_size=128, bits=4):
    if bits != 4:
        raise ValueError('Active deployment path supports INT4 only; INT8 is archived')
    if weight.ndim != 2 or weight.shape[1] % group_size:
        raise ValueError('Expected weight[N,K] with K divisible by group_size')
    if not torch.isfinite(weight).all():
        raise FloatingPointError('Cannot quantize nonfinite weights')
    grouped = weight.float().reshape(weight.size(0), -1, group_size)
    # Symmetric [-qmax,qmax]; use the stored FP16 scale in the reference.
    qmax = 2 ** (bits - 1) - 1
    scales = (grouped.abs().amax(-1) / qmax).clamp_min(torch.finfo(torch.float16).tiny).half()
    if not torch.isfinite(scales).all():
        raise FloatingPointError('Weight scales exceed FP16 range')
    q = (grouped / scales.float().unsqueeze(-1)).round().clamp(-qmax, qmax).to(torch.int8)
    return q.reshape_as(weight), scales


def dequantize(q, scales, group_size=128):
    return (q.float().reshape(q.size(0), -1, group_size) * scales.float().unsqueeze(-1)).reshape_as(q).half()


class ActivationCollector:
    """All-token mean-absolute statistics plus a bounded stratified token sample.

    Collect a small equal number of tokens per utterance rather than retaining
    only the first utterance. One sequential batch=1 model call per row assumed.
    """
    def __init__(self, module, utterances, sample_tokens=256, seed=0):
        if utterances < 1 or sample_tokens < 1:
            raise ValueError('Positive utterance/sample counts required')
        self.module = module
        self.utterances = utterances
        self.sample_tokens = sample_tokens
        self.seed = seed
        self.calls = 0
        self.tokens = 0
        self.sum_abs = None
        self.samples = []
        self.handle = module.register_forward_pre_hook(self.capture)

    def capture(self, module, args):
        if self.calls >= self.utterances:
            raise RuntimeError('More Linear invocations than calibration rows')
        x = args[0].detach().reshape(-1, module.in_features).to(module.weight.dtype)
        if not torch.isfinite(x).all():
            raise FloatingPointError('Nonfinite activation in calibration')
        total = x.float().abs().sum(0)
        self.sum_abs = total if self.sum_abs is None else self.sum_abs + total
        self.tokens += x.size(0)
        # Integer allocation gives exactly the requested sample budget across
        # utterances, independent of their durations. Usually 1-2 tokens/audio.
        before = self.calls * self.sample_tokens // self.utterances
        after = (self.calls + 1) * self.sample_tokens // self.utterances
        count = after - before
        if count:
            offset = (self.calls * 15485863 + self.seed * 32452843) % x.size(0)
            indices = (torch.arange(count, device=x.device) * max(1, x.size(0) // count) + offset) % x.size(0)
            self.samples.append(x[indices].clone())
        self.calls += 1

    def finish(self):
        self.handle.remove()
        if self.calls != self.utterances or not self.samples:
            raise RuntimeError(f'Calibration incomplete: {self.calls}/{self.utterances}')
        result = {'mean_abs': self.sum_abs / self.tokens,
                  'samples': torch.cat(self.samples), 'tokens': self.tokens}
        self.samples = []
        self.sum_abs = None
        return result


def search_awq(module, statistics, group_size=128, alpha_steps=10, bits=4):
    """Search activation-aware channel rescaling with per-Linear output MSE.

    W'=W*s, x'=x/s preserves the unquantized function. Search s from channel
    activation/relative-weight statistics; quantize W' groupwise and compare
    FP16 x' @ dequant(W') to the original layer on held calibration tokens.
    Also include unscaled RTN explicitly so search never loses to that baseline
    on this local objective. This is our AWQ-style implementation, not ModelOpt.
    """
    w = module.weight.detach().float()
    x = statistics['samples'].to(w.device).half()
    bias = None if module.bias is None else module.bias.detach()
    target = F.linear(x.to(module.weight.dtype), module.weight, bias).float()
    if not torch.isfinite(target).all():
        raise FloatingPointError('Protect this Linear: reference output is nonfinite')
    act = statistics['mean_abs'].to(w.device).float().clamp_min(1e-6)
    blocks = w.reshape(w.size(0), -1, group_size).abs()
    relative = blocks / blocks.amax(-1, keepdim=True).clamp_min(1e-6)
    weight_mean = relative.reshape_as(w).mean(0).clamp_min(1e-6)
    candidates = [('unscaled_rtn', torch.ones_like(act))]
    for step in range(alpha_steps + 1):
        alpha = step / alpha_steps
        channel_scale = (act.pow(alpha) / weight_mean.pow(1 - alpha)).clamp(1e-2, 1e2)
        channel_scale = channel_scale / (channel_scale.max() * channel_scale.min()).sqrt()
        candidates.append((alpha, channel_scale))
    best = None
    baseline_mse = None
    for alpha, channel_scale in candidates:
        # Store exact pre-scale to be used during reference execution/export.
        pre_scale = channel_scale.reciprocal().half()
        scaled_weight = (w / pre_scale.float()[None, :]).half()
        if not torch.isfinite(scaled_weight).all():
            continue
        q, scales = group_quantize(scaled_weight, group_size, bits=bits)
        x_scaled = x * pre_scale
        if not torch.isfinite(x_scaled).all():
            continue
        output = F.linear(x_scaled, dequantize(q, scales, group_size), bias)
        if not torch.isfinite(output).all():
            continue
        mse = float((output.float() - target).square().mean())
        if alpha == 'unscaled_rtn':
            baseline_mse = mse
        if best is None or mse < best['mse']:
            best = {'q': q.clone(), 'scales': scales.clone(), 'pre_scale': pre_scale.clone(),
                    'mse': mse, 'alpha': alpha}
    if best is None:
        raise FloatingPointError('No finite AWQ candidate; retain this Linear in floating point')
    best['rtn_mse'] = baseline_mse
    best['relative_mse'] = best['mse'] / max(float(target.square().mean()), 1e-12)
    return best


class PackedInt4Linear(nn.Module):
    """Packed checkpoint, dequantized FP16 reference execution (not INT4 GEMM)."""
    def __init__(self, packed_weight, scales, pre_scale, bias=None, group_size=128):
        super().__init__()
        if packed_weight.dtype != torch.uint8 or packed_weight.ndim != 2:
            raise ValueError('Packed weight must be uint8[N,K/2]')
        self.out_features = packed_weight.size(0)
        self.in_features = packed_weight.size(1) * 2
        if self.in_features % group_size or scales.shape != (self.out_features, self.in_features // group_size):
            raise ValueError('Invalid INT4 group scales')
        if pre_scale.shape != (self.in_features,):
            raise ValueError('Invalid activation pre-scale')
        if scales.dtype != torch.float16 or pre_scale.dtype != torch.float16:
            raise ValueError('Reference requires FP16 scales/pre-scale')
        if not torch.isfinite(scales).all() or not (scales > 0).all() or not torch.isfinite(pre_scale).all() or not (pre_scale > 0).all():
            raise ValueError('Scales must be positive and finite')
        if bias is not None and (bias.shape != (self.out_features,) or bias.dtype != torch.float16 or not torch.isfinite(bias).all()):
            raise ValueError('Bias must be finite FP16[N]')
        self.group_size = group_size
        self.register_buffer('packed_weight', packed_weight)
        self.register_buffer('scales', scales)
        self.register_buffer('pre_scale', pre_scale)
        self.register_buffer('bias', bias)
        # Nonpersistent: FP16 cache never masquerades as packed checkpoint data.
        self.register_buffer('_reference_weight', None, persistent=False)

    def forward(self, x):
        if self._reference_weight is None:
            self._reference_weight = dequantize(unpack_int4(self.packed_weight), self.scales, self.group_size)
        return F.linear(x.half() * self.pre_scale, self._reference_weight, self.bias)

    def artifact(self):
        return {'format': FORMAT, 'group_size': self.group_size,
                'packed_weight': self.packed_weight.detach().cpu(),
                'scales': self.scales.detach().cpu(), 'pre_scale': self.pre_scale.detach().cpu(),
                'bias': None if self.bias is None else self.bias.detach().cpu()}

    @classmethod
    def from_artifact(cls, artifact, device):
        if artifact.get('format') != FORMAT:
            raise ValueError('Unknown INT4 packing format; do not feed plugin-swizzled bytes here')
        return cls(artifact['packed_weight'].to(device), artifact['scales'].to(device),
                   artifact['pre_scale'].to(device),
                   None if artifact['bias'] is None else artifact['bias'].to(device), artifact['group_size'])

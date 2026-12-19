"""Explicit precision boundaries for the deployment-only SenseVoice adapter.

Residual/normalization and attention score arithmetic stay FP32. Eligible dense
and FSMN kernels use FP16; known high-range dense outputs stay FP32. This is a
floating-point control policy, NOT an INT4/INT8 quantizer.
"""
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


DEFAULT_POLICY = Path(__file__).resolve().parents[1] / 'configs' / 'deploy.json'


def load_precision_policy(path=DEFAULT_POLICY):
    policy = json.loads(Path(path).read_text())
    quant = policy['weight_quantization']
    if (policy.get('schema_version') != 1 or quant['bits'] != 4
            or quant['group_size'] != 128 or not quant['symmetric']
            or quant['activation_dtype'] != 'float16'
            or quant['output_dtype'] != 'float16'):
        raise ValueError('Policy must match the required W4A16/group128 plugin contract')
    protected = policy['fp32_linears']
    if not isinstance(protected, list) or not all(isinstance(n, str) for n in protected):
        raise ValueError('fp32_linears must be a list of module names')
    required = {'encoder.encoders.48.feed_forward.w_2', 'ctc.ctc_lo'}
    if not required.issubset(protected):
        raise ValueError('Policy must protect the known overflowing FFN and CTC head')
    return policy


class PrecisionLinear(nn.Linear):
    """Cast at a dense-kernel boundary instead of converting the residual stream."""
    @classmethod
    def from_linear(cls, source, dtype):
        # Avoid allocating another full set of weights before assigning parameters.
        result = cls.__new__(cls)
        nn.Module.__init__(result)
        result.in_features = source.in_features
        result.out_features = source.out_features
        result.weight = nn.Parameter(source.weight.detach().to(dtype), requires_grad=False)
        result.bias = (None if source.bias is None else
                       nn.Parameter(source.bias.detach().to(dtype), requires_grad=False))
        result.train(source.training)
        return result

    def forward(self, x):
        return F.linear(x.to(self.weight.dtype), self.weight, self.bias)


class SafeAttention(nn.Module):
    """SAN-M attention with FP32 score/softmax and FP32 branch addition."""
    def __init__(self, source, residual_dtype=None):
        super().__init__()
        self.residual_dtype = residual_dtype
        self.h, self.d_k = source.h, source.d_k
        self.linear_q_k_v = source.linear_q_k_v
        self.linear_out = source.linear_out
        self.fsmn_block = source.fsmn_block
        self.pad_fn = source.pad_fn
        self.dropout = source.dropout
        self.train(source.training)

    def forward(self, x, mask, mask_shfit_chunk=None, mask_att_chunk_encoder=None):
        batch, time, _ = x.shape
        q, k, v = self.linear_q_k_v(x).chunk(3, dim=-1)
        qh = q.reshape(batch, time, self.h, self.d_k).transpose(1, 2)
        kh = k.reshape(batch, time, self.h, self.d_k).transpose(1, 2)
        vh = v.reshape(batch, time, self.h, self.d_k).transpose(1, 2)
        fsmn_mask = mask.reshape(batch, -1, 1)
        if mask_shfit_chunk is not None:
            fsmn_mask = fsmn_mask * mask_shfit_chunk
        if v.dtype == torch.bfloat16:
            # Torch2.3 exports implicit bool*BF16 promotion as Cast(to=15),
            # which is ONNX COMPLEX128, not BFLOAT16 (16). Where avoids that
            # erroneous implicit cast and preserves exact 0/1 mask semantics.
            masked_v = torch.where(fsmn_mask.bool(), v, torch.zeros_like(v))
        else:
            masked_v = v * fsmn_mask
        memory = self.fsmn_block(self.pad_fn(masked_v.transpose(1, 2))).transpose(1, 2)
        memory = self.dropout(memory.float() + masked_v.float())
        if self.residual_dtype == torch.bfloat16:
            memory = torch.where(fsmn_mask.bool(), memory, torch.zeros_like(memory))
        else:
            memory = memory * fsmn_mask
        scores = (qh.float() * self.d_k ** -0.5) @ kh.float().transpose(-2, -1)
        attention_mask = mask if mask_att_chunk_encoder is None else mask * mask_att_chunk_encoder
        invalid = attention_mask.unsqueeze(1).eq(0)
        probs = torch.softmax(scores.masked_fill(invalid, -float('inf')), dim=-1)
        probs = self.dropout(probs.masked_fill(invalid, 0.0))
        context = (probs.to(vh.dtype) @ vh).transpose(1, 2).contiguous().reshape(batch, time, -1)
        output = self.linear_out(context).float() + memory
        return output if self.residual_dtype is None else output.to(self.residual_dtype)


def apply_bfloat16(model):
    """BF16 weights/residuals; FP32 normalization and score/softmax arithmetic.

    This is a new floating control, not a conversion of the FP16 INT4 artifact.
    The formerly overflowing FFN is deliberately BF16 to test exponent range.
    """
    model.to(dtype=torch.bfloat16)
    for module in model.modules():
        if isinstance(module, nn.LayerNorm):
            module.float()
    count = 0
    for name, module in list(model.named_modules()):
        if type(module).__name__ == 'MultiHeadedAttentionSANM':
            parent_name, _, child = name.rpartition('.')
            setattr(model.get_submodule(parent_name), child,
                    SafeAttention(module, residual_dtype=torch.bfloat16))
            count += 1
    return {'mode': 'bf16_floating_control_NOT_integer_quantized',
            'weights_and_residuals': 'bfloat16', 'attention_modules': count,
            'fp32_operations': ['LayerNorm internal arithmetic/parameters',
                                'QK scores', 'softmax', 'attention branch addition before BF16 cast'],
            'quantized': False}


def apply_mixed_precision(model, fp32_linears, attention_fp32=False):
    protected = set(fp32_linears)
    if attention_fp32:
        protected.update(name for name, module in model.named_modules()
                         if isinstance(module, nn.Linear) and '.self_attn.' in name)
    existing = {name for name, module in model.named_modules() if isinstance(module, nn.Linear)}
    unknown = protected - existing
    if unknown:
        raise ValueError(f'Unknown protected Linear modules: {sorted(unknown)}')
    replacements = []
    for name, module in list(model.named_modules()):
        if isinstance(module, nn.Linear):
            dtype = torch.float32 if name in protected or name.startswith('ctc.') else torch.float16
            parent_name, _, child = name.rpartition('.')
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, child, PrecisionLinear.from_linear(module, dtype))
            replacements.append({'name': name, 'weight_dtype': str(dtype)})
        elif isinstance(module, (nn.Conv1d, nn.Embedding)):
            module.half()
        elif isinstance(module, nn.LayerNorm):
            module.float()
    for name, module in list(model.named_modules()):
        if type(module).__name__ == 'MultiHeadedAttentionSANM':
            parent_name, _, child = name.rpartition('.')
            parent = model.get_submodule(parent_name)
            setattr(parent, child, SafeAttention(module))
    return {'mode': 'mixed_fp32_fp16_NOT_integer_quantized',
            'fp32_linears': sorted(protected), 'linears': replacements,
            'fp32_operations': ['residual stream', 'LayerNorm', 'QK scores', 'softmax',
                                'FSMN branch addition', 'attention branch addition', 'CTC head'],
            'quantized': False}

"""Flow-compatible FFN RTN INT4/BF16 packing, not AWQ or the old FP16 layout."""
import torch

FORMAT = 'signed_int4_even_N_low_Q_K_Nhalf_scale_Kgroup_N_bf16_v1'


def quantize(weight_kn):
    if weight_kn.ndim != 2 or weight_kn.dtype != torch.bfloat16:
        raise ValueError('Expected source BF16 weight[K,N]')
    k, n = weight_kn.shape
    if k % 128 or n % 64 or not torch.isfinite(weight_kn).all():
        raise ValueError('Expected finite group128 K and tile64 N')
    grouped = weight_kn.float().reshape(k // 128, 128, n)
    scales = (grouped.abs().amax(1) / 7).bfloat16()
    scales = torch.where(scales == 0, torch.ones_like(scales), scales)
    if not torch.isfinite(scales).all():
        raise FloatingPointError('Nonfinite BF16 scale')
    q = (grouped / scales.float()[:, None]).round().clamp(-7, 7).to(torch.int8).reshape(k, n)
    nibble = q.to(torch.int16) & 15
    packed = (nibble[:, 0::2] | nibble[:, 1::2] << 4).to(torch.uint8).view(torch.int8).contiguous()
    reconstructed = (q.float().reshape(k // 128, 128, n) * scales.float()[:, None]).bfloat16().reshape(k, n)
    return packed, scales, reconstructed, q


def unpack(packed):
    if packed.ndim != 2 or packed.dtype != torch.int8:
        raise ValueError('Expected packed INT8 byte container[K,N/2]')
    b = packed.view(torch.uint8)
    codes = torch.stack((b & 15, b >> 4), -1).reshape(packed.size(0), -1).short()
    return ((codes ^ 8) - 8).to(torch.int8)


def dequantize(packed, scales):
    q = unpack(packed)
    k, n = q.shape
    if k % 128 or scales.shape != (k // 128, n) or scales.dtype != torch.bfloat16:
        raise ValueError('Invalid BF16 group scale')
    return (q.float().reshape(k // 128, 128, n) * scales.float()[:, None]).bfloat16().reshape(k, n)


def apply_reference_ffn_quantization(wrapper):
    """Install reconstructed BF16 RTN weights solely for reference CER.

    This is not the memory-saving plugin execution; no speed/memory claim.
    Other parameters and modules are left byte-for-byte unchanged.
    """
    from torch import nn
    selected = [(name, module) for name, module in wrapper.named_modules()
                if isinstance(module, nn.Linear) and
                (name.endswith('.feed_forward.w_1') or name.endswith('.feed_forward.w_2'))]
    if len(selected) != 140:
        raise ValueError(f'Expected 140 FFN Linear modules, got {len(selected)}')
    shapes = {}
    with torch.no_grad():
        for name, module in selected:
            if module.weight.dtype != torch.bfloat16:
                raise ValueError('FFN RTN BF16 requires a BF16 source model')
            k, n = module.in_features, module.out_features
            if (k, n) not in ((512, 2048), (2048, 512)):
                raise ValueError(f'Unexpected FFN shape: {name}')
            _, _, recon, _ = quantize(module.weight.detach().T.contiguous())
            module.weight.copy_(recon.T)
            shapes[f'{k}/{n}'] = shapes.get(f'{k}/{n}', 0) + 1
    wrapper.precision_policy = {**wrapper.precision_policy, 'quantized': True,
                                'scheme': 'FFN_only_RTN_INT4_group128_BF16',
                                'execution': 'reconstructed_BF16_reference_NOT_native_INT4',
                                'quantized_linear_count': len(selected), 'shapes': shapes}
    return wrapper


def bf16_proto(name, tensor):
    import onnx
    x = tensor.detach().cpu().bfloat16().contiguous()
    return onnx.helper.make_tensor(name, onnx.TensorProto.BFLOAT16, list(x.shape),
                                  x.view(torch.int16).numpy().tobytes(), raw=True)


def bf16_from_proto(tensor):
    import numpy as np
    import onnx
    if tensor.data_type != onnx.TensorProto.BFLOAT16 or not tensor.raw_data:
        raise ValueError('Expected raw BF16 initializer')
    return torch.from_numpy(np.frombuffer(tensor.raw_data, dtype=np.int16).copy()).view(torch.bfloat16).reshape(tuple(tensor.dims))

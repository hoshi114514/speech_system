"""Local SenseVoice inference contract shared by baseline/export/calibration."""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[3]
# Explicitly select this repository's model and utilities, not ambient cwd modules.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from model import SenseVoiceSmall


class InferenceModel(nn.Module):
    def __init__(self, model, precision='fp16', precision_policy=None):
        super().__init__()
        self.model = model
        self.precision = precision
        self.precision_policy = precision_policy or {'mode': precision, 'quantized': False}
        self.register_buffer('event_emotion', torch.tensor([[1, 2]], dtype=torch.long))

    def forward(self, speech, speech_lengths, language, textnorm):
        speech = speech.to(self.model.embed.weight.dtype)
        language_query = self.model.embed(language.long()).unsqueeze(1)
        other_query = self.model.embed(self.event_emotion).expand(speech.size(0), -1, -1)
        norm_query = self.model.embed(textnorm.long()).unsqueeze(1)
        x = torch.cat((language_query, other_query, norm_query, speech), dim=1)
        if self.precision == 'mixed':
            x = x.float()
        input_lengths = speech_lengths + 4
        # The training encoder's sequence_mask is FP32 and promotes FSMN inputs
        # back to float, which is incompatible with FP16 Conv1d weights.
        # A boolean mask has identical 0/1 semantics without dtype promotion.
        encoder = self.model.encoder
        mask = (torch.arange(x.size(1), device=x.device)[None, :] < input_lengths[:, None])[:, None, :]
        x = x * encoder.output_size() ** 0.5
        # Keep phase/frequency arithmetic in FP32 to avoid avoidable rounding.
        # This alone did NOT improve the measured FP16 CER; the remaining
        # half-precision regression still needs independent diagnosis.
        positions = torch.arange(1, x.size(1) + 1, device=x.device)[None, :]
        position_encoding = encoder.embed.encode(positions, x.size(2), torch.float32)
        x = x + position_encoding.to(x.dtype)
        for layer in encoder.encoders0:
            x, mask = layer(x, mask)[:2]
        for layer in encoder.encoders:
            x, mask = layer(x, mask)[:2]
        x = encoder.after_norm(x)
        lengths = mask.squeeze(1).sum(1).to(torch.int32)
        for layer in encoder.tp_encoders:
            x, mask = layer(x, mask)[:2]
        encoded = encoder.tp_norm(x)
        return self.model.ctc.ctc_lo(encoded), lengths


def load_model(model_dir, device='cuda:0', half=True, precision=None, fp32_linears=None):
    precision = precision or ('fp16' if half else 'fp32')
    if precision not in ('fp32', 'fp16', 'mixed', 'bf16'):
        raise ValueError(f'Unsupported precision: {precision}')
    model_dir = Path(model_dir).resolve()
    model, kwargs = SenseVoiceSmall.from_pretrained(str(model_dir), device=device, disable_update=True)
    model.eval()
    policy = None
    if precision == 'bf16':
        from precision import apply_bfloat16
        policy = apply_bfloat16(model)
    elif precision == 'fp16':
        model.half()
    elif precision == 'mixed':
        from precision import apply_mixed_precision, load_precision_policy
        # Identified on train audio; policy selection/validation uses dev CER.
        deployment_policy = load_precision_policy()
        protected = (deployment_policy['fp32_linears']
                     if fp32_linears is None else fp32_linears)
        if not set(deployment_policy['fp32_linears']).issubset(protected):
            raise ValueError('Cannot remove configured FP32 protection via override')
        policy = apply_mixed_precision(model, protected)
        policy['deployment_target'] = deployment_policy
    frontend = kwargs['frontend'].eval()
    frontend.dither = 0.0
    return InferenceModel(model, precision, policy).to(device).eval(), frontend, kwargs['tokenizer'], kwargs


def features(wav_path, frontend):
    pcm, rate = sf.read(str(wav_path), dtype='float32', always_2d=True)
    if rate != frontend.fs or pcm.shape[1] != 1:
        raise ValueError(f'Expected {frontend.fs}Hz mono: {wav_path}; got {rate}Hz {pcm.shape[1]} channels')
    if len(pcm) < round(frontend.frame_length * rate / 1000):
        raise ValueError(f'Audio shorter than one fbank frame: {wav_path}')
    with torch.no_grad():
        feat, lengths = frontend(torch.from_numpy(pcm[:, 0]).unsqueeze(0), torch.tensor([len(pcm)]))
    return feat.float(), lengths.to(torch.int32)


def inputs_for(wav_path, frontend, device='cuda:0', language=3, textnorm=15):
    feat, lengths = features(wav_path, frontend)
    return (feat.to(device), lengths.to(device), torch.tensor([language], dtype=torch.int32, device=device), torch.tensor([textnorm], dtype=torch.int32, device=device))


def decode(logits, lengths, tokenizer, blank_id=0):
    valid = logits[0, :int(lengths[0])]
    if not torch.isfinite(valid).all():
        raise FloatingPointError('Nonfinite CTC logits: refuse to decode overflow/NaN as text')
    ids = valid.float().argmax(-1).unique_consecutive().tolist()
    ids = [i for i in ids if i != blank_id]
    return ids, tokenizer.decode(ids)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def export_assets(model_dir, output_dir, frontend, kwargs):
    source, output = Path(model_dir), Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    bpe = Path(kwargs['tokenizer_conf']['bpemodel'])
    shutil.copy2(bpe, output / bpe.name)
    cmvn_name = ''
    if frontend.cmvn_file:
        cmvn_name = Path(frontend.cmvn_file).name
        shutil.copy2(frontend.cmvn_file, output / cmvn_name)
    tokens = kwargs.get('token_list')
    if tokens is None:
        sp = kwargs['tokenizer'].sp
        tokens = [sp.id_to_piece(i) for i in range(sp.get_piece_size())]
    (output / 'tokens.json').write_text(json.dumps(tokens, ensure_ascii=False))
    config = {
        'sample_rate': frontend.fs, 'num_mel_bins': frontend.n_mels,
        'frame_length_ms': frontend.frame_length, 'frame_shift_ms': frontend.frame_shift,
        'lfr_m': frontend.lfr_m, 'lfr_n': frontend.lfr_n, 'dither': frontend.dither,
        'snip_edges': frontend.snip_edges, 'window_type': frontend.window,
        'low_freq': 20, 'high_freq': 0, 'cmvn_file': cmvn_name,
        'bpe_model': bpe.name, 'vocab_file': 'tokens.json', 'blank_id': 0,
        'language': 3, 'textnorm': 15, 'feature_dim': frontend.n_mels * frontend.lfr_m,
        'model_sha256': sha256(source / 'model.pt'),
    }
    (output / 'frontend.json').write_text(json.dumps(config, indent=2) + '\n')
    return config


def linear_inventory(wrapper):
    result = []
    for name, module in wrapper.named_modules():
        if isinstance(module, nn.Linear):
            aligned = module.in_features % 128 == 0 and module.out_features % 64 == 0
            protected = module.weight.dtype == torch.float32
            eligible = name.startswith('model.encoder.') and aligned and not protected
            if protected:
                reason = 'precision policy requires FP32; exclude from integer quantization'
            elif not aligned:
                reason = 'unaligned input/output; retain floating-point kernel'
            elif not name.startswith('model.encoder.'):
                reason = 'outside encoder allowlist'
            else:
                reason = 'FP16 encoder Linear aligned to group128; candidate pending CER validation'
            result.append({'name': name, 'k': module.in_features, 'n': module.out_features,
                           'weight_dtype': str(module.weight.dtype),
                           'weight_parameters': module.weight.numel(), 'awq_candidate': eligible,
                           'reason': reason})
    return result

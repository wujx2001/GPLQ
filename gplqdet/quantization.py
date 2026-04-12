from copy import deepcopy
from typing import Dict, Optional, Sequence

import torch
import torch.nn as nn

from gplq.stage1_qat.layers import QuantAct, QuantMatMul
from gplq.stage2_ptq.quant_modules import QuantConv2d, QuantLinear
from mmdet.models.backbones.swin import WindowMSA


def _module_device(module: nn.Module) -> torch.device:
    for tensor in list(module.parameters()) + list(module.buffers()):
        return tensor.device
    return torch.device('cpu')


def _module_dtype(module: nn.Module) -> torch.dtype:
    for tensor in module.parameters():
        return tensor.dtype
    return torch.float32


def _replace_module(root: nn.Module, full_name: str, new_module: nn.Module) -> None:
    if '.' in full_name:
        parent_name, child_name = full_name.rsplit('.', 1)
        parent = root
        for part in parent_name.split('.'):
            parent = getattr(parent, part)
    else:
        parent = root
        child_name = full_name
    setattr(parent, child_name, new_module)


def _sanitize_quant_cfg(base_cfg: Optional[Dict]) -> Dict:
    cfg = deepcopy(base_cfg or {})
    cfg.pop('module_overrides', None)
    cfg.pop('window_msa_overrides', None)
    return cfg


def _sanitize_weight_quant_cfg(base_cfg: Optional[Dict]) -> Dict:
    cfg = deepcopy(base_cfg or {})
    cfg.pop('module_overrides', None)
    return cfg


def _act_quant_cfg(base_cfg: Optional[Dict],
                   channel_wise: bool,
                   nbits: Optional[int] = None) -> Dict:
    cfg = _sanitize_quant_cfg(base_cfg)
    cfg.setdefault('nbits', 4)
    cfg.setdefault('signed', True)
    cfg.setdefault('offset', False)
    cfg.setdefault('learned', True)
    cfg.setdefault('mixpre', False)
    if nbits is not None:
        cfg['nbits'] = nbits
    cfg['channel_wise'] = channel_wise
    return cfg


def _weight_quant_cfg(base_cfg: Optional[Dict],
                      n_bits: Optional[int] = None,
                      channel_wise: Optional[bool] = None) -> Dict:
    cfg = _sanitize_weight_quant_cfg(base_cfg)
    cfg.setdefault('n_bits', 4)
    cfg.setdefault('channel_wise', False)
    if n_bits is not None:
        cfg['n_bits'] = n_bits
    if channel_wise is not None:
        cfg['channel_wise'] = channel_wise
    return cfg


def _get_module_override(name: str, base_cfg: Optional[Dict]) -> Dict:
    overrides = deepcopy((base_cfg or {}).get('module_overrides', []))
    merged = {}
    for override in overrides:
        match = override.get('match')
        if match and match in name:
            merged.update({k: v for k, v in override.items() if k != 'match'})
    return merged


def _build_module_quant_cfg(name: str,
                            base_cfg: Optional[Dict],
                            default_channel_wise: bool) -> Dict:
    override = _get_module_override(name, base_cfg)
    return _act_quant_cfg(
        base_cfg,
        channel_wise=override.get('channel_wise', default_channel_wise),
        nbits=override.get('nbits'))


def _weight_override_n_bits(override: Dict) -> Optional[int]:
    if 'n_bits' in override:
        return override['n_bits']
    if 'nbits' in override:
        return override['nbits']
    return None


def _build_weight_quant_cfg(name: str,
                            base_cfg: Optional[Dict]) -> Dict:
    override = _get_module_override(name, base_cfg)
    return _weight_quant_cfg(
        base_cfg,
        n_bits=_weight_override_n_bits(override),
        channel_wise=override.get('channel_wise'))


def _window_msa_cfg(base_cfg: Optional[Dict]) -> Dict:
    return deepcopy((base_cfg or {}).get('window_msa_overrides', {}))


class GPLQWindowMSA(nn.Module):
    """Swin WindowMSA wrapper for MMDetection 3.x activation quantization."""

    def __init__(self, float_module: WindowMSA, act_quant_cfg: Optional[Dict] = None):
        super().__init__()
        msa_cfg = _window_msa_cfg(act_quant_cfg)
        qkv_cfg = _act_quant_cfg(
            act_quant_cfg,
            channel_wise=msa_cfg.get('qkv_channel_wise', True),
            nbits=msa_cfg.get('qkv_nbits'))
        proj_cfg = _act_quant_cfg(
            act_quant_cfg,
            channel_wise=msa_cfg.get('proj_channel_wise', True),
            nbits=msa_cfg.get('proj_nbits'))
        matmul_cfg = _act_quant_cfg(
            act_quant_cfg,
            channel_wise=msa_cfg.get('matmul_channel_wise', False),
            nbits=msa_cfg.get('matmul_nbits'))

        self.embed_dims = float_module.embed_dims
        self.window_size = float_module.window_size
        self.num_heads = float_module.num_heads
        self.scale = float_module.scale
        self.init_cfg = getattr(float_module, 'init_cfg', None)

        self.relative_position_bias_table = float_module.relative_position_bias_table
        self.register_buffer(
            'relative_position_index',
            float_module.relative_position_index,
            persistent=False)

        self.qkv = float_module.qkv
        self.attn_drop = float_module.attn_drop
        self.proj = float_module.proj
        self.proj_drop = float_module.proj_drop
        self.softmax = float_module.softmax

        self.qkv_quant = QuantAct(**qkv_cfg)
        self.qk_matmul = QuantMatMul(**matmul_cfg)
        self.av_matmul = QuantMatMul(**matmul_cfg)
        self.proj_quant = QuantAct(**proj_cfg)

        device = _module_device(float_module)
        dtype = _module_dtype(float_module)
        self.to(device=device, dtype=dtype)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        batch_size, num_tokens, embed_dims = x.shape
        qkv = self.qkv_quant(self.qkv(x))
        qkv = qkv.reshape(batch_size, num_tokens, 3, self.num_heads,
                          embed_dims // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        q = q * self.scale
        attn = self.qk_matmul(q, k.transpose(-2, -1))

        relative_position_bias = self.relative_position_bias_table[
            self.relative_position_index.view(-1)].view(
                self.window_size[0] * self.window_size[1],
                self.window_size[0] * self.window_size[1],
                -1)
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            num_windows = mask.shape[0]
            attn = attn.view(batch_size // num_windows, num_windows,
                             self.num_heads, num_tokens, num_tokens)
            attn = attn + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, num_tokens, num_tokens)

        attn = self.softmax(attn)
        attn = self.attn_drop(attn)

        x = self.av_matmul(attn, v).transpose(1, 2).reshape(batch_size, num_tokens, embed_dims)
        x = self.proj_quant(self.proj(x))
        x = self.proj_drop(x)
        return x


def _build_quant_seq(module: nn.Module, quant_cfg: Dict) -> nn.Sequential:
    device = _module_device(module)
    dtype = _module_dtype(module)
    q_act = QuantAct(**quant_cfg)
    quant_seq = nn.Sequential(module, q_act)
    quant_seq.to(device=device, dtype=dtype)
    return quant_seq


def apply_gplq_qat(model: nn.Module,
                   input_quant_params: Optional[Dict] = None,
                   skip_modules: Sequence[str] = (),
                   channel_wise: bool = True) -> nn.Module:
    replacements = []

    for name, module in model.named_modules():
        if any(skip in name for skip in skip_modules):
            continue
        if '.w_msa.' in name:
            continue
        if isinstance(module, GPLQWindowMSA):
            continue
        if isinstance(module, WindowMSA):
            replacements.append((name, GPLQWindowMSA(module, input_quant_params)))
        elif isinstance(module, nn.Conv2d):
            quant_cfg = _build_module_quant_cfg(
                name, input_quant_params, default_channel_wise=channel_wise)
            replacements.append(
                (name, _build_quant_seq(module, quant_cfg)))
        elif isinstance(module, nn.Linear):
            quant_cfg = _build_module_quant_cfg(
                name, input_quant_params, default_channel_wise=channel_wise)
            replacements.append(
                (name, _build_quant_seq(module, quant_cfg)))

    for name, new_module in replacements:
        _replace_module(model, name, new_module)

    setattr(model, '_gplq_qat_applied', True)
    return model


def _copy_linear_state(src: nn.Linear, dst: QuantLinear) -> None:
    dst.weight.data.copy_(src.weight.data)
    if src.bias is None:
        dst.register_parameter('bias', None)
    else:
        dst.bias.data.copy_(src.bias.data)


def _copy_conv_state(src: nn.Conv2d, dst: QuantConv2d) -> None:
    dst.weight.data.copy_(src.weight.data)
    if src.bias is None:
        dst.register_parameter('bias', None)
    else:
        dst.bias.data.copy_(src.bias.data)


def apply_gplq_ptq(model: nn.Module,
                   weight_quant_params: Optional[Dict] = None,
                   skip_modules: Sequence[str] = ()) -> nn.Module:
    replacements = []
    base_cfg = _weight_quant_cfg(weight_quant_params)

    for name, module in model.named_modules():
        if any(skip in name for skip in skip_modules):
            continue
        if isinstance(module, (QuantConv2d, QuantLinear)):
            continue

        device = _module_device(module)
        dtype = _module_dtype(module)
        override = _get_module_override(name, weight_quant_params)
        override_n_bits = _weight_override_n_bits(override)

        if isinstance(module, nn.Conv2d):
            current_cfg = _build_weight_quant_cfg(name, weight_quant_params)
            if 'patch_embed' in name and override_n_bits is None:
                current_cfg['n_bits'] = max(current_cfg.get('n_bits', 4), 8)
            new_module = QuantConv2d(
                module.in_channels,
                module.out_channels,
                module.kernel_size,
                stride=module.stride,
                padding=module.padding,
                dilation=module.dilation,
                groups=module.groups,
                bias=module.bias is not None,
                weight_quant_params=current_cfg).to(device=device, dtype=dtype)
            _copy_conv_state(module, new_module)
            replacements.append((name, new_module))
        elif isinstance(module, nn.Linear):
            new_module = QuantLinear(
                module.in_features,
                module.out_features,
                weight_quant_params=_build_weight_quant_cfg(
                    name, weight_quant_params)).to(device=device, dtype=dtype)
            _copy_linear_state(module, new_module)
            replacements.append((name, new_module))

    for name, new_module in replacements:
        _replace_module(model, name, new_module)

    setattr(model, '_gplq_ptq_applied', True)
    return model


def set_weight_quant_state(model: nn.Module, enabled: bool = True) -> None:
    for module in model.modules():
        if isinstance(module, (QuantConv2d, QuantLinear)):
            module.set_quant_state(weight_quant=enabled)

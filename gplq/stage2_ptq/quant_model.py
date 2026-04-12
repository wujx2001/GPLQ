import torch
import torch.nn as nn
import torch.nn.functional as F
from .quant_modules import QuantConv2d, QuantLinear
from copy import deepcopy

def quant_model(model, weight_quant_params={}):

    # path_embed 8-bit
    embedding_weight_quant_params = deepcopy(weight_quant_params)
    embedding_weight_quant_params['n_bits'] = 8

    # head 8-bit
    head_weight_quant_params = deepcopy(weight_quant_params)
    head_weight_quant_params['n_bits'] = 8

    module_dict={}
    for name, m in model.named_modules():
        module_dict[name] = m
        idx = name.rfind('.')
        if idx == -1:
            idx = 0
        father_name = name[:idx]
        if father_name in module_dict:
            father_module = module_dict[father_name]
        else:
            raise RuntimeError(f"father module {father_name} not found")
        
        if isinstance(m, nn.Conv2d):
            # Embedding Layer
            assert 'patch_embed' in name or 'conv1' in name
            idx = idx + 1 if idx != 0 else idx

            new_m = QuantConv2d(
                m.in_channels,
                m.out_channels,
                m.kernel_size,
                m.stride,
                m.padding,
                m.dilation,
                m.groups,
                m.bias is not None,
                embedding_weight_quant_params
            )
            new_m.weight.data = m.weight.data
            new_m.bias = m.bias
            setattr(father_module, name[idx:], new_m)
        elif isinstance(m, nn.Linear):
            # Linear Layer
            idx = idx + 1 if idx != 0 else idx
            if 'qkv' in name or 'fc1' in name or 'reduction' in name or 'linear1' in name:
                new_m = QuantLinear(m.in_features, m.out_features, weight_quant_params)
            elif 'head' in name or 'fc.' in name:
                new_m = QuantLinear(m.in_features, m.out_features, head_weight_quant_params)
            else:
                new_m = QuantLinear(m.in_features, m.out_features, weight_quant_params)
            new_m.weight.data = m.weight.data
            new_m.bias = m.bias
            setattr(father_module, name[idx:], new_m)

    return model

def set_quant_state(model, weight_quant=False):
    for m in model.modules():
        if isinstance(m, (QuantConv2d, QuantLinear)):
            m.set_quant_state(weight_quant)

def initialize_weight_quantizers(model):
    """Initialize PTQ weight quantizers directly from the module weights."""
    initialized = 0
    for module in model.modules():
        if not isinstance(module, (QuantConv2d, QuantLinear)):
            continue
        quantizer = module.weight_quantizer
        quantizer.delta, quantizer.zero_point = quantizer.init_quantization_scale(
            module.weight.detach(),
            quantizer.channel_wise,
        )
        quantizer.inited = True
        initialized += 1
    return initialized

# =============================================================================
# =============================================================================
def compute_quantized_params(model, local_rank=0, log_file=None):
    """Estimate the quantized model size in megabytes.

    This helper was moved from the legacy utility module so Stage 2
    evaluation scripts can reuse a single implementation.
    """
    if log_file:
        def write(print_obj, log_file=log_file, end='\n'):
            print(print_obj, end=end)
            if log_file is not None:
                with open(log_file, 'a') as f:
                    print(print_obj, end=end, file=f)
    else:
        def write(*args, **kwargs):
            pass

    quantized_params = 0
    for _name_, _module_ in model.named_modules():
        if len(_module_._parameters) > 0:
                for k in _module_._parameters:
                    if _module_._parameters[k] is not None:
                        if (k == 'weight') and hasattr(_module_, 'weight_quantizer'):
                            n_bits_ = _module_.weight_quantizer.n_bits
                        elif 'lora_weight' in k or 'lora_A' in k or 'lora_B' in k:
                            n_bits_ = 16
                        else:
                            n_bits_ = torch.finfo(_module_._parameters[k].dtype).bits

                        numel = _module_._parameters[k].numel()
                        num_bits = numel * n_bits_
                        quantized_params += num_bits
                        if local_rank == 0:
                            write('quantized_params : {}.{} : {} * {} = {}'.format(_name_, k, n_bits_, numel, num_bits), log_file=log_file)

    return quantized_params // 8 / 1e6

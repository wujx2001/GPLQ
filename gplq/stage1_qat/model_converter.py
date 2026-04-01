import torch
import torch.nn as nn
from copy import deepcopy

from models.swin_transformer import MatMul
from gplq.stage1_qat.layers import QuantAct, QuantMatMul

__all__ = ['apply_quantization']
def apply_quantization(model,
                       input_quant_params=None,
                       skip_modules=(),
                       channel_wise=False):
    """
    Converts a model to a QAT-ready version by replacing modules.
    Conv2d/Linear are followed by QuantAct. MatMul is replaced by QuantMatMul.
    Args:
        model: nn.Module, the model to be quantized.
        input_quant_params: dict, default quantization parameters for layers.
        skip_modules: tuple of substrings, module names containing these substrings will be skipped.
        channel_wise: bool, whether to use channel-wise quantization for activations by default.
    """
    print(f"Applying quantization to model. Default activation channel_wise: {channel_wise}")
    input_quant_params = deepcopy(input_quant_params) if input_quant_params else {}
    input_quant_params.setdefault('channel_wise', channel_wise)

    embed_params = {
        'nbits': 8,
        'signed': True,
        'offset': False,
        'mixpre': False,
        'channel_wise': True,
    }

    head_linear_params = {
        'nbits': 8,
        'signed': False,
        'offset': False,
        'mixpre': False,
        'channel_wise': False,
    }

    module_dict = {}
    processed_modules = set()

    for name, m in model.named_modules():
        if m in processed_modules:
            continue

        if any(skip in name for skip in skip_modules):
            print(f"Skipping quantization for module subtree: {name}")
            for sub_name, sub_m in m.named_modules():
                processed_modules.add(sub_m)
            continue

        idx = name.rfind('.')
        parent_name = name[:idx] if idx != -1 else ''
        try:
            parent_mod = model
            if parent_name:
                for part in parent_name.split('.'):
                    parent_mod = getattr(parent_mod, part)
        except AttributeError:
            print(f"Warning: Could not find parent module for {name}. Skipping.")
            processed_modules.add(m)
            continue

        target_layer = None
        params = None
        replacement_module = None

        if isinstance(m, nn.Conv2d):
            target_layer = m
            if 'embed' in name:
                 params = deepcopy(embed_params)
            else:
                 params = deepcopy(input_quant_params)

            # is_variable_shape_layer = (...)
            # if is_variable_shape_layer and params.get('channel_wise', False):
            #      print(f"Overriding to layer-wise activation quantization for {name}...")
            #      params['channel_wise'] = False

            q_act = QuantAct(**params)
            replacement_module = nn.Sequential(target_layer, q_act)
            print(f"Replacing Conv2d: {name} with Sequential(Conv2d, QuantAct), params: {params}")

        elif isinstance(m, nn.Linear):
            target_layer = m
            
            params = deepcopy(input_quant_params)

            
            is_swin_critical_layer = False
            if is_swin_critical_layer and not params.get('channel_wise', False):
                print(f"Overriding to channel-wise activation quantization for critical layer: {name}")
                params['channel_wise'] = True

            if 'embed' in name:
                 
                 params = deepcopy(embed_params)
            elif 'head' in name: 
                 
                 params = deepcopy(head_linear_params)
            

            q_act = QuantAct(**params)
            replacement_module = nn.Sequential(target_layer, q_act)
            print(f"Replacing Linear: {name} with Sequential(Linear, QuantAct), params: {params}")

            # is_variable_shape_layer = (...)
            # if is_variable_shape_layer and params.get('channel_wise', False):
            #      print(f"Overriding to layer-wise activation quantization for {name}...")
            #      params['channel_wise'] = False

            # q_act = QuantAct(**params)
            # replacement_module = nn.Sequential(target_layer, q_act)
            # print(f"Replacing Linear: {name} with Sequential(Linear, QuantAct), params: {params}")

        # elif isinstance(m, MatMul):
        #     # continue
        #     target_layer = m
        #     params = deepcopy(input_quant_params)
        #     print('matmul params:', params)
        #     replacement_module = QuantMatMul(**params)
        #     print(f"Replacing MatMul: {name} with QuantMatMul, params: {params}")

        elif isinstance(m, MatMul):
            target_layer = m
            params = deepcopy(input_quant_params)
            params['channel_wise'] = False
            replacement_module = QuantMatMul(**params)
            print(f"Replacing MatMul: {name} with QuantMatMul, params: {params}")

        if target_layer is not None and replacement_module is not None:
            _replace_module(parent_mod, name, target_layer, replacement_module)
            processed_modules.add(target_layer)
            if isinstance(replacement_module, nn.Sequential):
                processed_modules.add(replacement_module)
                for child in replacement_module.children():
                    processed_modules.add(child)
            else: # QuantMatMul
                processed_modules.add(replacement_module)
                processed_modules.add(replacement_module.quant_a)
                processed_modules.add(replacement_module.quant_b)
        else:
             processed_modules.add(m)

    return model

def _replace_module(parent_mod, full_name, orig_layer, quant_layer):
    """
    Replace orig_layer under parent_mod with quant_layer.
    Copies state_dict if quant_layer is Sequential(orig, ...).
    """
    attr = full_name.split('.')[-1]
    current_mod = getattr(parent_mod, attr)

    if current_mod is not orig_layer:
        # print(f"Warning: Module {full_name} seems to have been replaced already or is not the expected instance. Skipping replacement.")
        return

    if isinstance(quant_layer, nn.Sequential) and hasattr(quant_layer, '0') and isinstance(quant_layer[0], type(orig_layer)):
         try:
             quant_layer[0].load_state_dict(orig_layer.state_dict())
             # print(f"Copied state dict for {full_name}")
         except RuntimeError as e:
             print(f"Error copying state dict for {full_name}: {e}")
             pass

    setattr(parent_mod, attr, quant_layer)
    # print(f"Replaced {full_name} successfully.")
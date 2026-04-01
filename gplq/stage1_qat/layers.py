# gplq/layers.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
from enum import Enum
from torch.nn.parameter import Parameter
# Assuming _quan_base and other dependencies are correctly set up
# from ._quan_base import _Conv2dQ, _LinearQ

__all__ = ['QuantAct', 'QuantMatMul'] # Added QuantMatMul here

# --- Helper functions (grad_scale, round_pass, bit_pass, clamp) remain the same ---
def grad_scale(x, scale):
    y = x
    y_grad = x * scale
    return y.detach() - y_grad.detach() + y_grad

def round_pass(x):
    y = x.round()
    y_grad = x
    return y.detach() - y_grad.detach() + y_grad

def bit_pass(x: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        x.clamp_(2, 8) # In-place clamp the parameter data
    x_round = x.round() # Use the rounded value
    return x_round.detach() - x.detach() + x

def clamp(x, minv, maxv):
    if not isinstance(minv, torch.Tensor):
        minv = torch.tensor(minv, dtype=x.dtype, device=x.device)
    if not isinstance(maxv, torch.Tensor):
        maxv = torch.tensor(maxv, dtype=x.dtype, device=x.device)
    return torch.min(torch.max(x, minv), maxv)

def _lp_loss(pred, tgt, p=2.0, reduction='all'):
    """
    loss function measured in L_p Norm (adapted from RepQViT)
    reduction: 'all' (mean over all elements) or 'channel' (mean per channel)
    """
    if pred.dim() == 2 and reduction == 'channel': # [N, C]
         loss = (pred - tgt).abs().pow(p).mean(dim=0) # [C]
    elif pred.dim() == 4 and reduction == 'channel': # [B, C, H, W]
         loss = (pred - tgt).abs().pow(p).mean(dim=[0, 2, 3]) # [C]
    elif reduction == 'all':
         loss = (pred-tgt).abs().pow(p).mean()
    else:
         loss = (pred-tgt).abs().pow(p).mean()
    return loss

@torch.no_grad()
def _quantize_test(x, min_val, max_val, n_bits, signed, offset):
    """
    Helper to test asymmetric quantization (adapted from RepQViT)
    min_val/max_val can be scalars or per-channel tensors.
    """
    if signed:
        qmin, qmax = -2**(n_bits - 1), 2**(n_bits - 1) - 1
    else:
        qmin, qmax = 0, 2**n_bits - 1

    delta = (max_val - min_val) / (qmax - qmin if (qmax - qmin) != 0 else 1.0)
    delta = torch.max(delta, torch.tensor(1e-6, device=delta.device)) # Avoid div by zero

    # This matches the QuantAct forward: x_q = (round((x - beta) / alpha).clamp()) * alpha + beta
    # where alpha = delta, beta = min_val
    if offset:
        beta = min_val
    else:
        beta = torch.zeros_like(delta)
        
    x_norm = (x - beta) / delta
    x_round = torch.round(x_norm)
    x_clamp = clamp(x_round, qmin, qmax)
    x_q = x_clamp * delta + beta
    return x_q

class Qmodes(Enum):
    layer_wise = 1
    kernel_wise = 2

# Dummy classes for type checking if _quan_base is not available
class _Conv2dQ(nn.Module): pass
class _LinearQ(nn.Module): pass

class _ActQ(nn.Module):
    """Base class for Activation Quantization"""
    def __init__(self, channel_wise=False, **kwargs_q):
        super(_ActQ, self).__init__()
        # quantization configuration
        self.channel_wise = channel_wise
        self.kwargs_q = self._get_default_kwargs_q(kwargs_q, layer_type=self)
        # validate bitwidth
        bits = self.kwargs_q['nbits']
        if not (bits >= 2 and bits <= 8): # Allow fractional bits if mixpre=True
            raise ValueError(f"nbits must be in [2,8], got {bits}")
        # bitwidth parameter
        self.nbits = Parameter(torch.tensor([float(bits)]), requires_grad=self.kwargs_q['mixpre'])
        # learned stepsize flag
        self.learned = self.kwargs_q['learned']
        self.signed = self.kwargs_q.get('signed', True)
        self.offset = self.kwargs_q.get('offset', False)
        # Note: 'dim' is removed as it's now dynamic

        # stepsize and offset parameters
        if not self.channel_wise:
            # Layer-wise: Initialize alpha/beta with size 7 (for bits 2-8)
            self.alpha = Parameter(torch.zeros(7), requires_grad=self.learned)
            if self.offset:
                self.beta = Parameter(torch.zeros(7), requires_grad=self.learned)
        else:
            # Channel-wise: Initialize as None, will be created in initialize_scale_offset
            self.alpha = None
            if self.offset:
                self.beta = None
        # calibration state: 0=collect, 1=quantize
        self.register_buffer('init_state', torch.zeros(1))
        self.act_samples = [] if self.learned else None # Only collect if learned

    def _get_default_kwargs_q(self, kwargs_q, layer_type):
        default = {'nbits': 8, 'learned': True, 'mixpre': False} # Default settings
        if isinstance(layer_type, _Conv2dQ):
             default.update({'mode': Qmodes.layer_wise}) # Example default for Conv
        if isinstance(layer_type, _ActQ):
            default.update({'signed': True, 'offset': False}) # Default for Act
        for k, v in default.items():
            kwargs_q.setdefault(k, v)
        return kwargs_q

    def extra_repr(self):
        s = f"channel_wise={self.channel_wise}, nbits={self.nbits.item():.2f}, signed={self.signed}, offset={self.offset}, learned={self.learned}, mixpre={self.kwargs_q['mixpre']}"
        if self.channel_wise and self.alpha is None:
             s += ", INIT_PENDING"
        elif self.channel_wise and self.alpha is not None:
             s += f", num_channels={self.alpha.shape[1]}"
        if self.learned and hasattr(self, 'act_samples') and self.act_samples is not None and self.init_state.item() == 0 : # Check if list exists and state
             s+= f", collecting samples ({len(self.act_samples)} collected)"
        return s

    def _determine_channel_dim(self, x_dim):
        """Determines the channel dimension based on tensor dimensionality."""
        if self.channel_wise:
            if x_dim == 4:
                return 1  # Typical [B, C, H, W]
            elif x_dim == 2 or x_dim == 3:
                return -1 # Typical [B, C] or [B, L, C] / [B, C, L] -> choose last
            else:
                return -1 # Default to last dimension
        else:
            return None # Not applicable for layer-wise

    @torch.no_grad()
    def initialize_scale_offset(self, device):
        """Initializes alpha and beta based on collected activation samples."""
        if not self.learned:
            # print("Warning: initialize_scale_offset called but learned=False. Skipping.")
            self.init_state.fill_(1)
            return
        if self.init_state.item() == 1:
             # print("Warning: Already initialized.")
             return
        if self.act_samples is None or not self.act_samples:
             raise RuntimeError(f"No activation samples collected for initialization (learned=True). Layer: {self.extra_repr()}")

        print(f"Initializing scale/offset from {len(self.act_samples)} collected samples...")
        
        target_bits_int = int(round(self.nbits.item())) # Use rounded current bit width for init

        # --- Layer-wise specific handling ---
        if not self.channel_wise:
            print("  Layer-wise init...")
            if not all(s.dim() == 1 for s in self.act_samples):
                 # print("Warning: Layer-wise samples were not flattened during collection. Flattening now.")
                 flattened_list = [s.flatten() for s in self.act_samples]
            else:
                 flattened_list = self.act_samples

            flattened_samples = torch.cat(flattened_list, dim=0).to(device).float()
            self.act_samples.clear() # Free memory early
            num_samples = flattened_samples.numel()
            max_samples_for_quantile = 5e6 

            if num_samples > max_samples_for_quantile:
                 print(f"  Sampling {int(max_samples_for_quantile)} out of {num_samples} elements for percentile search...")
                 indices = torch.randperm(num_samples, device=device)[:int(max_samples_for_quantile)]
                 sampled_flattened = flattened_samples[indices]
            elif num_samples == 0:
                 print("Warning: No data points found in collected samples for layer-wise init. Using default range [0, 1].")
                 sampled_flattened = torch.tensor([0.0, 1.0], device=device) # Add dummy values to prevent error
            else:
                 print(f"  Using all {num_samples} elements for percentile search...")
                 sampled_flattened = flattened_samples 

            # # ===> MODIFIED: Use RepQViT percentile search <===
            # best_score = 1e+10
            # # Fallback to simple min/max
            # min_val = torch.min(sampled_flattened)
            # max_val = torch.max(sampled_flattened)
            # pct_list = [0.999, 0.9999, 0.99999] # From RepQViT
            
            # for pct in pct_list:
            #     try:
            #         new_min = torch.quantile(sampled_flattened, 1.0 - pct)
            #         new_max = torch.quantile(sampled_flattened, pct)
            #     except RuntimeError: # Fallback for quantile
            #         print(f"  Warning: torch.quantile failed for pct={pct}. Using np.percentile.")
            #         cpu_samples = sampled_flattened.cpu().numpy()
            #         new_min = torch.tensor(np.percentile(cpu_samples, (1.0 - pct) * 100), device=device, dtype=torch.float)
            #         new_max = torch.tensor(np.percentile(cpu_samples, pct * 100), device=device, dtype=torch.float)
                
            #     # Test this min/max
            #     q_samples = _quantize_test(sampled_flattened, new_min, new_max, target_bits_int, self.signed, self.offset)
            #     score = _lp_loss(sampled_flattened, q_samples, reduction='all')
                
            #     if score < best_score:
            #         best_score = score
            #         min_val = new_min
            #         max_val = new_max
            
            # print(f"  Layer-wise best range: [{min_val.item():.4f}, {max_val.item():.4f}] (L2 score={best_score:.4f})")
            # # ===> END MODIFICATION <===

            print(f"  Using simple 0.1% quantile clipping (from layers_old.py logic)...")
            try:
                min_val = torch.quantile(sampled_flattened, 0.001)
                max_val = torch.quantile(sampled_flattened, 0.999)
                print(f"  Layer-wise 0.1%/99.9% range: [{min_val.item():.4f}, {max_val.item():.4f}]")
            except RuntimeError:
                print("  Warning: torch.quantile failed. Falling back to min/max.")
                min_val = torch.min(sampled_flattened)
                max_val = torch.max(sampled_flattened)

            max_val = torch.max(max_val, min_val + 1e-6)
            min_vals = torch.full((7,), min_val.item(), device=device)
            max_vals = torch.full((7,), max_val.item(), device=device)

        # --- Channel-wise specific handling ---
        else: # Channel-wise
            if len(self.act_samples) > 1:
                first_shape = self.act_samples[0].shape
                for i in range(1, len(self.act_samples)):
                    if self.act_samples[i].shape[1:] != first_shape[1:]:
                        raise RuntimeError(f"Channel-wise samples have inconsistent shapes for concatenation. Layer: {self.extra_repr()}. Sample 0 shape: {first_shape}, Sample {i} shape: {self.act_samples[i].shape}.")

            all_samples = torch.cat(self.act_samples, dim=0).to(device).float()
            self.act_samples.clear() # Free memory

            sample_dim = all_samples.dim()
            channel_dim_abs = self._determine_channel_dim(sample_dim)

            if channel_dim_abs is None: raise RuntimeError("Channel dimension could not be determined.")
            if channel_dim_abs < 0: channel_dim_abs = sample_dim + channel_dim_abs

            num_channels = all_samples.shape[channel_dim_abs]
            print(f"  Channel-wise init for {num_channels} channels (dim {channel_dim_abs})...")

            if self.alpha is None: self.alpha = Parameter(torch.zeros(7, num_channels, device=device), requires_grad=self.learned)
            if self.offset and self.beta is None: self.beta = Parameter(torch.zeros(7, num_channels, device=device), requires_grad=self.learned)

            dims_permute = list(range(sample_dim)); dims_permute.pop(channel_dim_abs); dims_permute.append(channel_dim_abs)
            permuted_samples = all_samples.permute(*dims_permute)
            flattened_samples = permuted_samples.flatten(0, -2) # Shape: [N_elements, C]

            num_elements_per_channel = flattened_samples.shape[0]
            max_elements_per_channel = 1e6 # Limit per channel
            if num_elements_per_channel > max_elements_per_channel:
                 print(f"  Sampling {int(max_elements_per_channel)} out of {num_elements_per_channel} elements per channel...")
                 indices = torch.randperm(num_elements_per_channel, device=device)[:int(max_elements_per_channel)]
                 sampled_flattened = flattened_samples[indices, :]
            elif num_elements_per_channel == 0:
                 print("Warning: No data points found in collected samples for channel-wise init. Using default range [0, 1].")
                 sampled_flattened = torch.zeros((1, num_channels), device=device) # Dummy data
                 num_elements_per_channel = 1 # Avoid div by zero
            else:
                 sampled_flattened = flattened_samples

            # ===> MODIFIED: Use RepQViT percentile search (vectorized) <===
            best_scores = torch.full((num_channels,), 1e+10, device=device)
            # Fallback to simple min/max
            min_vals = torch.min(sampled_flattened, dim=0)[0] # Shape [C]
            max_vals = torch.max(sampled_flattened, dim=0)[0] # Shape [C]
            pct_list = [0.999, 0.9999, 0.99999] # From RepQViT

            for pct in pct_list:
                try:
                    new_mins = torch.quantile(sampled_flattened, 1.0 - pct, dim=0) # Shape [C]
                    new_maxs = torch.quantile(sampled_flattened, pct, dim=0)       # Shape [C]
                except RuntimeError:
                     print(f"  Warning: torch.quantile (channel-wise) failed for pct={pct}. Using np.percentile loop.")
                     # Slower fallback
                     cpu_samples = sampled_flattened.cpu().numpy()
                     new_mins_list = [np.percentile(cpu_samples[:, c], (1.0 - pct) * 100) for c in range(num_channels)]
                     new_maxs_list = [np.percentile(cpu_samples[:, c], pct * 100) for c in range(num_channels)]
                     new_mins = torch.tensor(new_mins_list, device=device, dtype=torch.float)
                     new_maxs = torch.tensor(new_maxs_list, device=device, dtype=torch.float)
                
                # Vectorized test: [N, C] vs [1, C]
                q_samples = _quantize_test(sampled_flattened, new_mins.unsqueeze(0), new_maxs.unsqueeze(0), target_bits_int, self.signed, self.offset)
                scores = _lp_loss(sampled_flattened, q_samples, reduction='channel') # Shape [C]
                
                # Update the best min/max for each channel
                update_mask = scores < best_scores
                min_vals[update_mask] = new_mins[update_mask]
                max_vals[update_mask] = new_maxs[update_mask]
                best_scores[update_mask] = scores[update_mask]
            
            print(f"  Channel-wise best range: min_mean={min_vals.mean().item():.4f}, max_mean={max_vals.mean().item():.4f} (avg L2 score={best_scores.mean().item():.4f})")
            # ===> END MODIFICATION <===

            max_vals = torch.max(max_vals, min_vals + 1e-6) # Handle min == max

        # --- Common Calculation: Scale (delta) and Offset (beta) ---
        # (Calculation logic remains the same)
        if self.signed:
            qmin = -2**(target_bits_int - 1); qmax = 2**(target_bits_int - 1) - 1
            delta = (max_vals - min_vals) / (qmax - qmin if (qmax - qmin) != 0 else 1.0)
        else: # Unsigned
            qmin = 0; qmax = 2**target_bits_int - 1
            delta = (max_vals - min_vals) / (qmax if qmax != 0 else 1.0)

        delta.clamp_(min=1e-6)
        alpha_init = delta

        # ===> FIX: beta_init is min_val if offset=True <===
        if self.offset:
             beta_init = min_vals # The dequantized zero
        else:
             beta_init = torch.zeros_like(delta)
        # ===> END FIX <===

        # --- Assign Parameters ---
        bit_idx_to_assign = target_bits_int - 2
        if self.channel_wise:
            self.alpha.data[bit_idx_to_assign] = alpha_init
            if self.offset: self.beta.data[bit_idx_to_assign] = beta_init
        else:
            self.alpha.data[bit_idx_to_assign] = alpha_init.item() if alpha_init.numel() == 1 else alpha_init[bit_idx_to_assign]
            if self.offset: 
                self.beta.data[bit_idx_to_assign] = beta_init.item() if beta_init.numel() == 1 else beta_init[bit_idx_to_assign]

        print(f"  Initialization complete for {target_bits_int}-bit.")
        self.init_state.fill_(1)
        self.act_samples = None # Clear samples

# --- QuantAct Class ---
class QuantAct(_ActQ): # Inherit from the base class
    def __init__(self, nbits=8, signed=True, offset=False,
                 learned=True, mixpre=False, channel_wise=False, **kwargs):
        super(QuantAct, self).__init__(channel_wise=channel_wise,
                                       nbits=nbits, signed=signed,
                                       offset=offset, learned=learned,
                                       mixpre=mixpre, **kwargs)

    def forward(self, x):
        # --- Calibration Collection ---
        if self.learned and self.init_state.item() == 0:
            if self.act_samples is not None:
                 sample = x.detach().cpu()
                 self.act_samples.append(sample)
            return x

        # --- Initialization & Parameter Checks ---
        if self.learned and self.init_state.item() == 0:
             print(f"Warning: QuantAct layer {self.extra_repr()} learned=True but init_state=0. Passing through.")
             return x
        if (self.channel_wise and self.alpha is None) or \
           (not self.channel_wise and not hasattr(self, 'alpha')):
             print(f"Warning: QuantAct parameters missing. Passing through. Layer: {self.extra_repr()}")
             return x

        # --- Quantization Logic ---
        current_nbits = bit_pass(self.nbits); n = int(current_nbits.item())
        if self.signed: Qn, Qp = -2**(n - 1), 2**(n - 1) - 1
        else: Qn, Qp = 0, 2**n - 1
        g = 1.0 / math.sqrt(x.numel() * Qp) if x.numel() > 0 else 1.0
        bit_index = n - 2
        
        # Ensure bit_index is valid
        if not (0 <= bit_index < 7):
             raise IndexError(f"Calculated bit_index {bit_index} (from nbits={n}) is out of bounds for alpha/beta (size 7).")

        if self.channel_wise:
            channel_dim = self._determine_channel_dim(x.dim())
            if channel_dim is None: raise ValueError("Channel dimension not determined.")
            channel_dim_abs = channel_dim if channel_dim >= 0 else x.dim() + channel_dim
            
            if self.alpha is None or self.alpha.shape[1] != x.shape[channel_dim_abs]:
                 print(f"Warning: Channel count mismatch. Init: {self.alpha.shape[1] if self.alpha is not None else 'None'}, Input: {x.shape[channel_dim_abs]}. Passing through. Layer: {self.extra_repr()}")
                 return x
                 
            raw_alpha = self.alpha[bit_index].clamp(min=1e-6)
            # ===> FIX: Add hasattr check <===
            raw_beta = self.beta[bit_index] if self.offset and hasattr(self, 'beta') and self.beta is not None else torch.zeros_like(raw_alpha)
            shape = [1] * x.dim(); shape[channel_dim_abs] = raw_alpha.shape[0]
            alpha = grad_scale(raw_alpha.view(*shape), g)
            beta = raw_beta.view(*shape) 
        else: # Layer-wise
            raw_alpha = self.alpha[bit_index].clamp(min=1e-6)
            # ===> FIX: Add hasattr check <===
            raw_beta = self.beta[bit_index] if self.offset and hasattr(self, 'beta') and self.beta is not None else torch.tensor(0.0, device=x.device)
            alpha = grad_scale(raw_alpha, g); beta = raw_beta
        
        # ===> DELETED FAULTY CODE BLOCK <===
        # All the reasoning comments and the faulty if/else block that
        # caused the UnboundLocalError have been removed from here.

        # --- Correct Forward Pass ---
        # This is the correct logic for (asymmetric) quantization
        # where alpha=scale and beta=min_val (the dequantized zero)
        x_norm = (x - beta) / alpha
        x_round = round_pass(x_norm)
        x_clamp = clamp(x_round, Qn, Qp)
        x_q = x_clamp * alpha + beta
        return x_q

# --- QuantMatMul class (No changes needed) ---
class QuantMatMul(nn.Module):
    def __init__(self, nbits=8, signed=True, offset=False, learned=True, mixpre=False, channel_wise=False):
        super().__init__()
        self.quant_a = QuantAct(nbits=nbits, signed=signed, offset=offset, learned=learned, mixpre=mixpre, channel_wise=channel_wise)
        self.quant_b = QuantAct(nbits=nbits, signed=signed, offset=offset, learned=learned, mixpre=mixpre, channel_wise=channel_wise)
    def initialize_scales(self, device):
        print(f"Initializing scales for QuantMatMul inputs ({self.quant_a.extra_repr()})")
        self.quant_a.initialize_scale_offset(device)
        self.quant_b.initialize_scale_offset(device)
        print("QuantMatMul scale initialization complete.")
    def forward(self, a, b):
        a_quant = self.quant_a(a); b_quant = self.quant_b(b)
        return torch.matmul(a_quant, b_quant)
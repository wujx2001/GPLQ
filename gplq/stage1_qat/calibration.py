import os
import numpy
import numpy as np
numpy.set_printoptions(threshold=1e-6)
import torch
from pathlib import Path

from utils.logging import MetricLogger
from utils.distributed import is_dist_avail_and_initialized
from gplq.stage1_qat.layers import QuantAct, QuantMatMul


def _verbose_calibration_enabled() -> bool:
    value = os.environ.get('GPLQ_VERBOSE_CALIBRATION', '')
    return value.lower() in {'1', 'true', 'yes', 'on'}


@torch.no_grad()
def calibrate_activation_quantizers(data_loader, model, device, output_dir, sample_iters=5):
    metric_logger = MetricLogger(delimiter="  ")
    header = 'Initialization:'
    verbose_calibration = _verbose_calibration_enabled()

    if isinstance(output_dir, str):
        output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    with (output_dir / "scales.txt").open("w") as f:
        print(f"\n[Activation Init] Resetting {sum(1 for m in model.modules() if isinstance(m, (QuantAct, QuantMatMul)))} modules")

        for m in model.modules():
            if isinstance(m, (QuantAct, QuantMatMul)):
                if isinstance(m, QuantAct):
                    assert hasattr(m, 'act_samples'), f"Module {m} lacks act_samples attribute"
                    assert hasattr(m, 'nbits'), f"Module {m} lacks nbits attribute"
                elif isinstance(m, QuantMatMul):
                    assert hasattr(m.quant_a, 'act_samples'), f"Module {m}.quant_a lacks act_samples attribute"
                    assert hasattr(m.quant_a, 'nbits'), f"Module {m}.quant_a lacks nbits attribute"
                    assert hasattr(m.quant_b, 'act_samples'), f"Module {m}.quant_b lacks act_samples attribute"
                    assert hasattr(m.quant_b, 'nbits'), f"Module {m}.quant_b lacks nbits attribute"

        model.eval()
        f.write("\nactivation scales:\n")
        n = 0
        while n < sample_iters:
            for data_batch in metric_logger.log_every(data_loader, 10, header):
                if isinstance(data_batch, (list, tuple)):
                    images = data_batch[0]
                elif isinstance(data_batch, dict):
                    images = data_batch.get('img', data_batch.get('image'))
                    if images is None:
                        raise ValueError("Cannot find image tensor in data batch dict. Expected key 'img' or 'image'.")
                else:
                    images = data_batch

                if not isinstance(images, torch.Tensor):
                     raise TypeError(f"Expected image batch to be a Tensor, but got {type(images)}")

                images = images.to(device, non_blocking=True)

                if verbose_calibration:
                    print(f"[Sample {n}] Input shape: {images.shape}")
                    print(f"[Sample {n}] Input range: {images.min():.4f}~{images.max():.4f}")

                hook_handles = []
                if verbose_calibration:
                    for name, module in model.named_modules():
                        if isinstance(module, QuantAct):
                            def hook(module, input, output, name=name):
                                if input and isinstance(input[0], torch.Tensor):
                                    print(f"Hook [{name}] input_max={input[0].abs().max():.4f} output_max={output.abs().max():.4f}")
                                else:
                                    print(f"Hook [{name}] output_max={output.abs().max():.4f} (input not tensor or empty)")
                            hook_handles.append(module.register_forward_hook(hook))

                try:
                    # rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
                    # print(f"[Rank {rank}] Input device: {images.device}")

                    with torch.no_grad():
                        outputs = model(images)

                except Exception as e:
                    raise RuntimeError(f"Forward pass failed at sample {n}: {str(e)}")
                finally:
                    for h in hook_handles:
                        h.remove()

                n += 1
                if n >= sample_iters:
                    break
            if n >= sample_iters:
                 break

        init_modules = []
        for name, m in model.named_modules():
            if isinstance(m, QuantAct):
                init_modules.append((name, m))

        for name, m_init in init_modules:
            print(f"Processing: {name} ({m_init.__class__.__name__})")
            assert hasattr(m_init, 'act_samples'), f"{name} missing act_samples"
            assert hasattr(m_init, 'nbits'), f"{name} missing nbits"
            assert hasattr(m_init, 'initialize_scale_offset'), f"{name} missing initialize_scale_offset method"

            samples = m_init.act_samples
            if len(samples) < 1:
                print(f"Warning: {name}: No valid samples collected during {sample_iters} iterations. Skipping initialization.")
                m_init.alpha = None
                if hasattr(m_init, 'beta'): m_init.beta = None
                continue

            print(f"[{name}] Initializing with {len(samples)} samples")
            try:
                m_init.initialize_scale_offset(device)
            except Exception as e:
                 print(f"Error during initialize_scale_offset for {name}: {str(e)}")
                 # raise RuntimeError(f"Initialization failed for {name}") from e
                 print(f"Skipping parameter logging for {name} due to initialization error.")
                 continue

            if m_init.alpha is None:
                 print(f"Warning: {name} alpha is None after initialization. Skipping logging.")
                 continue

            target_bit_idx = int(m_init.nbits.item()) - 2

            if not (0 <= target_bit_idx < m_init.alpha.shape[0]):
                 print(f"Warning: Invalid target_bit_idx {target_bit_idx} for {name} with alpha shape {m_init.alpha.shape}. Skipping logging.")
                 continue

            if m_init.channel_wise:
                if m_init.alpha.shape[1] == 0:
                     print(f"Warning: {name} channel_wise alpha has 0 channels. Skipping logging.")
                     continue
                alpha_ch_vals = m_init.alpha.data[target_bit_idx, :]
                offset_ch_vals = m_init.beta.data[target_bit_idx, :] if m_init.offset and m_init.beta is not None else torch.zeros_like(alpha_ch_vals)

                f.write(f"{name} (channel_wise={alpha_ch_vals.shape[0]}): "
                        f"alpha_mean={alpha_ch_vals.mean().item():.6f}, alpha_std={alpha_ch_vals.std().item():.6f}, "
                        f"offset_mean={offset_ch_vals.mean().item():.6f}, offset_std={offset_ch_vals.std().item():.6f}\n")
                # for c in range(alpha_ch_vals.shape[0]):
                #     f.write(f"  {name}.ch{c}: alpha={alpha_ch_vals[c].item():.6f}, offset={offset_ch_vals[c].item():.6f}\n")
            else:
                alpha_val = m_init.alpha.data[target_bit_idx].item()
                offset_val = 0.0
                if m_init.offset and m_init.beta is not None:
                     if 0 <= target_bit_idx < m_init.beta.shape[0]:
                         offset_val = m_init.beta.data[target_bit_idx].item()
                     else:
                         print(f"Warning: Invalid target_bit_idx {target_bit_idx} for {name} beta shape {m_init.beta.shape}. Using offset=0.")

                f.write(f"{name} (layer_wise): alpha={alpha_val:.6f}, offset={offset_val:.6f}\n")

    total_quant_modules = 0
    initialized_quant_modules = 0
    uninitialized_list = []

    for name, m in model.named_modules():
         if isinstance(m, QuantAct):
             total_quant_modules += 1
             if hasattr(m, 'alpha') and m.alpha is not None:
                 initialized_quant_modules += 1
             else:
                 uninitialized_list.append(name)
         elif isinstance(m, QuantMatMul):
             for sub_name, sub_m in [('quant_a', m.quant_a), ('quant_b', m.quant_b)]:
                 full_sub_name = f"{name}.{sub_name}"
                 total_quant_modules += 1
                 if hasattr(sub_m, 'alpha') and sub_m.alpha is not None:
                     initialized_quant_modules += 1
                 else:
                     uninitialized_list.append(full_sub_name)

    print(f"\n[Summary] Total Quant Modules (QuantAct instances) = {total_quant_modules}")
    print(f"[Summary] Initialized Quant Modules = {initialized_quant_modules}")

    if initialized_quant_modules != total_quant_modules:
        print(f"Warning: {total_quant_modules - initialized_quant_modules} modules might not have been initialized (possibly due to no samples collected):")
        for uname in uninitialized_list:
             print(f"  - {uname}")
        # raise RuntimeError(f"{total_quant_modules - initialized_quant_modules} modules failed initialization: {uninitialized_list}")

    if is_dist_avail_and_initialized():
         metric_logger.synchronize_between_processes()

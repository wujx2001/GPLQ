import argparse
import os
import torch
import copy
import torch.nn as nn
import copy
from tqdm import tqdm
from contextlib import suppress

from tools.output_layout import prepare_stage2_output_dir

from tools.train_stage1 import get_args_parser
from models import swin_transformer
from timm.models import create_model
from timm.utils import NativeScaler

from utils import datasets as gplq_datasets
from utils.torch_load_compat import torch_load_checkpoint
from gplq.stage1_qat import model_converter as gplq_quantizer
from gplq.stage1_qat import calibration as gplq_calibration
from gplq.utils import engine as gplq_engine

from gplq.stage2_ptq.quant_model import (
    quant_model, 
    set_quant_state, 
    compute_quantized_params
)
from torch.utils.data import Dataset

def print_gpu_memory(tag=""):
    """Print the current GPU memory usage."""
    if torch.cuda.is_available():
        print(f"[{tag}] GPU memory allocated: {torch.cuda.memory_allocated() / 1024**2:.2f} MB")
        print(f"[{tag}] GPU memory reserved: {torch.cuda.memory_reserved() / 1024**2:.2f} MB")

class FeatureDataset(Dataset):
    """Feature dataset used during QwT compensation."""
    def __init__(self, X):
        self.X = X
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, item):
        return self.X[item]

class CompensationBlock(nn.Module):
    """Linear compensation block used by QwT."""
    def __init__(self, W, b, r2_score, block, linear_init=True, local_rank=0, block_id=None):
        super(CompensationBlock, self).__init__()
        self.block = block
        
        self.lora_weight = nn.Parameter(torch.zeros((W.size(0), W.size(1))))
        self.lora_bias = nn.Parameter(torch.zeros(W.size(1)))
        
        if linear_init and (r2_score > 0):
            self.lora_weight.data.copy_(W)
            self.lora_bias.data.copy_(b)
            print(f'Block {block_id}: using linear initialization')
        else:
            nn.init.zeros_(self.lora_weight)
            nn.init.zeros_(self.lora_bias)
            print(f'Block {block_id}: using LoRA-style zero initialization')
    
    def forward(self, x):
        out = self.block(x)
        
        x_dtype = x.dtype
        lora_weight = self.lora_weight.to(x_dtype)
        lora_bias = self.lora_bias.to(x_dtype)
        
        out = out + x @ lora_weight + lora_bias
        
        return out

def linear_regression(X, Y, block_id=0):
    """Solve the linear regression used for QwT compensation."""
    X = X.reshape(-1, X.size(-1))
    Y = Y.reshape(-1, Y.size(-1))

    X = X.float()
    Y = Y.float()

    X_add_one = torch.cat([X, torch.ones(size=[X.size(0), ], device=X.device).reshape(-1, 1)], dim=-1)
    
    X_add_one_T = X_add_one.t()
    
    try:
        W_overall = torch.linalg.pinv(X_add_one_T @ X_add_one) @ X_add_one_T @ Y
    except torch.linalg.LinAlgError:
        print(f"Warning: pseudo-inverse failed for block {block_id}; falling back to torch.linalg.solve.")
        W_overall = torch.linalg.solve(X_add_one_T @ X_add_one, X_add_one_T @ Y)

    W = W_overall[:-1, :]
    b = W_overall[-1, :]
    
    Y_pred = X @ W + b
    
    abs_loss = (Y - Y_pred).abs().mean()
    
    ss_tot = torch.sum((Y - Y.mean(dim=0)).pow(2))
    ss_res = torch.sum((Y - Y_pred).pow(2))
    r2_score = 1 - ss_res / ss_tot
    
    print(f'Block: {block_id}      abs: {abs_loss:.6f}      r2: {r2_score:.3f}')
    
    return W, b, r2_score

def main():
    parser = argparse.ArgumentParser('GPLQ Stage 2 Evaluation', parents=[get_args_parser()])
    
    parser.add_argument('--apply_weight_quant', action='store_true', help='Apply weight quantization in Stage 2')
    parser.add_argument('--apply_compensation', action='store_true', help='Apply QwT linear compensation after PTQ')
    parser.add_argument('--start_block', type=int, default=0, help='First block index that uses linear initialization for compensation')
    parser.add_argument('--compensation-samples', type=int, default=512, 
                        help='Number of samples used for QwT compensation (default: 512)')
    parser.add_argument(
        '--flatten-run-dir',
        action='store_true',
        help='Do not create an auto-generated timestamp subdirectory under output_dir.',
    )

    args = parser.parse_args()
    prepare_stage2_output_dir(args, tag_prefix="stage2_imagenet")
    device = torch.device(args.device)

    dataset_val, nb_classes_val = gplq_datasets.build_dataset(is_train=False, args=args)
    args.nb_classes = nb_classes_val

    data_loader_val = torch.utils.data.DataLoader(
        dataset_val, batch_size=args.batch_size, num_workers=args.num_workers, 
        pin_memory=args.pin_mem, drop_last=False
    )

    amp_autocast = suppress
    if args.use_amp:
        print("Using Automatic Mixed Precision (AMP) for evaluation.")
        amp_autocast = torch.cuda.amp.autocast
    else:
        print("AMP is disabled for evaluation.")

    print(f"Creating model: {args.model}")
    model = create_model(
        args.model,
        pretrained=False,
        num_classes=args.nb_classes,
        drop_rate=args.drop,
        drop_path_rate=args.drop_path,
        return_feature_type='avg'
    )

    if args.output_dir:
        print(f"[Stage2] Run output directory: {args.output_dir}")

    quant_params = {
        'nbits': args.abits,
        'signed': not args.act_unsigned,
        'offset': args.use_offset,
        'learned': not args.fixed_scale,
        'mixpre': args.mixpre,
        'channel_wise': args.act_channel_wise
    }
    print(f"Activation Quantization parameters: {quant_params}")

    print("Applying activation quantization structure to model...")
    model = gplq_quantizer.apply_quantization(
        model,
        input_quant_params=quant_params,
        skip_modules=('head',),
        channel_wise=quant_params['channel_wise']
    )
    model.to(device)

    print("Calibrating activation quantizers (Stage 1)...")
    gplq_calibration.calibrate_activation_quantizers(
        data_loader_val, model, device, args.output_dir, sample_iters=1
    )
    
    if args.resume:
        print(f"Loading Stage 1 checkpoint from: {args.resume}")
        checkpoint = torch_load_checkpoint(args.resume, map_location='cpu')
        model.load_state_dict(checkpoint['model'], strict=False)
    else:
        print("Warning: --resume was not provided. Evaluation will use calibration-only weights instead of a trained Stage 1 checkpoint.")
    
    print("\n=== Evaluating Stage 1 model (activation quantization only) ===")
    model.eval()
    act_quant_metrics = gplq_engine.evaluate(data_loader_val, model, device, amp_autocast=amp_autocast)
    act_quant_acc1 = act_quant_metrics['acc1']
    act_quant_acc5 = act_quant_metrics['acc5']
    print(f"Stage 1 (Act-QAT) accuracy: Top-1 {act_quant_acc1:.2f}%, Top-5 {act_quant_acc5:.2f}%")

    ptq_acc1 = ptq_acc5 = None
    comp_acc1 = comp_acc5 = None

    if args.apply_weight_quant:
        print("\n=== Stage 2: applying weight quantization (PTQ) ===")
        
        base_model = copy.deepcopy(model)
        
        wq_params = {'n_bits': args.wbits, 'channel_wise': True}
        print(f"Weight Quantization (PTQ) parameters: {wq_params}")
        
        q_model = quant_model(model, weight_quant_params=wq_params)
        q_model.to(device)
        q_model.eval()
        
        print("Initializing weight quantizers...")
        set_quant_state(q_model, weight_quant=True)
        
        calib_data = None
        for images, _ in data_loader_val:
            calib_data = images.to(device)
            break
            
        with torch.no_grad(), amp_autocast():
            _ = q_model(calib_data)
        
        ptq_params = compute_quantized_params(q_model, local_rank=0, log_file=None)
        print(f'W{args.wbits}A{args.abits} PTQ model size: {ptq_params:.3f} MB')
        
        print("\n=== Evaluating PTQ model (W-PTQ + Act-QAT) ===")
        q_model.eval()
        ptq_metrics = gplq_engine.evaluate(data_loader_val, q_model, device, amp_autocast=amp_autocast)
        ptq_acc1 = ptq_metrics['acc1']
        ptq_acc5 = ptq_metrics['acc5']
        print(f"PTQ model accuracy: Top-1 {ptq_acc1:.2f}%, Top-5 {ptq_acc5:.2f}%")
        
        if args.apply_compensation:
            print("\n=== Stage 2: applying linear compensation (QwT) ===")
            
            LINEAR_COMPENSATION_SAMPLES = args.compensation_samples
            print(f"\nCompensation sample count: {LINEAR_COMPENSATION_SAMPLES}")
            print_gpu_memory("Before compensation")
            
            with torch.no_grad():
                output_t_cpu = []
                sample_count = 0
                for i, (image, _) in enumerate(tqdm(data_loader_val, desc="Extracting compensation features")):
                    image = image.to(device)
                    with amp_autocast():
                        t_out = q_model.forward_before_blocks(image)
                    output_t_cpu.append(t_out.detach().cpu())
                    sample_count += image.shape[0]
                    if sample_count >= LINEAR_COMPENSATION_SAMPLES:
                        break
                
                output_t = torch.cat(output_t_cpu, dim=0)[:LINEAR_COMPENSATION_SAMPLES]
                del output_t_cpu
            
            print_gpu_memory("After feature extraction")
            
            feature_set = FeatureDataset(output_t)
            feature_loader = torch.utils.data.DataLoader(
                feature_set, batch_size=args.batch_size, shuffle=False, 
                num_workers=args.num_workers
            )
            
            output_previous_cpu = output_t
            
            for layer_id in range(len(q_model.layers)):
                print(f"Processing layer {layer_id + 1}/{len(q_model.layers)}")
                current_layer = q_model.layers[layer_id]
                current_base_layer = base_model.layers[layer_id]
                
                for block_id in range(len(current_layer.blocks)):
                    print(f"  Processing block {block_id + 1}/{len(current_layer.blocks)}")
                    print_gpu_memory(f"layer{layer_id}_block{block_id}_start")
                    
                    feature_set.X = output_previous_cpu
                    
                    block = current_layer.blocks[block_id]
                    base_block = current_base_layer.blocks[block_id]
                    
                    all_inputs = []
                    all_fp_outputs = []
                    all_quant_outputs = []
                    
                    for i, t_out in enumerate(feature_loader):
                        t_out = t_out.to(device)
                        
                        with torch.no_grad(), amp_autocast():
                            full_precision_out = base_block(t_out)
                            quant_out = block(t_out)
                        
                        all_inputs.append(t_out.cpu())
                        all_fp_outputs.append(full_precision_out.cpu())
                        all_quant_outputs.append(quant_out.cpu())
                    
                    t_out_tensor = torch.cat(all_inputs, dim=0).to(device)
                    fp_out_tensor = torch.cat(all_fp_outputs, dim=0).to(device)
                    quant_out_tensor = torch.cat(all_quant_outputs, dim=0).to(device)
                    
                    print_gpu_memory(f"layer{layer_id}_block{block_id}_data_ready")
                    
                    global_block_id = sum(q_model.depths[:layer_id]) + block_id
                    W, b, r2_score = linear_regression(t_out_tensor, fp_out_tensor - quant_out_tensor, block_id=global_block_id)
                    
                    del t_out_tensor, fp_out_tensor, quant_out_tensor
                    torch.cuda.empty_cache()
                    
                    current_layer.blocks[block_id] = CompensationBlock(
                        W=W, b=b, r2_score=r2_score, block=current_layer.blocks[block_id], 
                        linear_init=True if global_block_id >= args.start_block else False, 
                        local_rank=0, block_id=global_block_id
                    )
                    q_model.to(device)
                    
                    print_gpu_memory(f"layer{layer_id}_block{block_id}_comp_done")
                    
                    qwerty_block = current_layer.blocks[block_id]
                    next_block_inputs = []
                    
                    for i, t_out in enumerate(feature_loader):
                        t_out = t_out.to(device)
                        with torch.no_grad(), amp_autocast():
                            previous_out = qwerty_block(t_out)
                            
                            if (current_layer.downsample is not None) and (block_id == len(current_layer.blocks)-1):
                                previous_out = current_layer.downsample(previous_out)
                        
                        next_block_inputs.append(previous_out.cpu())
                    
                    output_previous_cpu = torch.cat(next_block_inputs, dim=0)
                    
                    del all_inputs, all_fp_outputs, all_quant_outputs, next_block_inputs
                    torch.cuda.empty_cache()
                    print_gpu_memory(f"layer{layer_id}_block{block_id}_end")
            
            print_gpu_memory("After compensation")
            
            model = q_model
            print("Compensated model is ready.")
            
            print("\n=== Evaluating compensated (QwT) model ===")
            model.eval()
            comp_metrics = gplq_engine.evaluate(data_loader_val, model, device, amp_autocast=amp_autocast)
            comp_acc1 = comp_metrics['acc1']
            comp_acc5 = comp_metrics['acc5']
            print(f"Compensated (QwT) accuracy: Top-1 {comp_acc1:.2f}%, Top-5 {comp_acc5:.2f}%")
        
        else: # (if args.apply_compensation)
            model = q_model

    print("\n========================================")
    print(f"GPLQ evaluation summary (A{args.abits}-bit, W{args.wbits}-bit)")
    print(f"  Model: {args.model}")
    print(f"  Stage 1 checkpoint: {args.resume}")
    print("----------------------------------------")
    print(f"Stage 1 (Act-QAT only)  : Top-1 {act_quant_acc1:.2f}%, Top-5 {act_quant_acc5:.2f}%")
    
    if args.apply_weight_quant:
        print(f"Stage 2 (W-PTQ)         : Top-1 {ptq_acc1:.2f}%, Top-5 {ptq_acc5:.2f}%")
        if args.apply_compensation:
            print(f"Stage 2 (W-PTQ + QwT)   : Top-1 {comp_acc1:.2f}%, Top-5 {comp_acc5:.2f}%")
            print("----------------------------------------")
            ptq_to_comp_gain = comp_acc1 - ptq_acc1
            print(f"QwT Top-1 improvement: {ptq_to_comp_gain:+.2f}%")
    print("========================================")

    if args.output_dir:
        summary_path = os.path.join(args.output_dir, "results_summary.txt")
        lines = [
            f"model: {args.model}",
            f"stage1_checkpoint: {args.resume}",
            f"act_qat_top1: {act_quant_acc1:.4f}",
            f"act_qat_top5: {act_quant_acc5:.4f}",
        ]
        if ptq_acc1 is not None:
            lines.append(f"ptq_top1: {ptq_acc1:.4f}")
            lines.append(f"ptq_top5: {ptq_acc5:.4f}")
        if comp_acc1 is not None:
            lines.append(f"qwt_top1: {comp_acc1:.4f}")
            lines.append(f"qwt_top5: {comp_acc5:.4f}")
        with open(summary_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        print(f"[Stage2] Summary written to: {summary_path}")

if __name__ == '__main__':
    main()
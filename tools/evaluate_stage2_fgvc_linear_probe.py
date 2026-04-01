import argparse
import os
import torch
import copy
import torch.nn as nn
import copy
from tqdm import tqdm
from contextlib import suppress
import time

from tools.output_layout import prepare_stage2_output_dir

from tools.train_stage1 import get_args_parser
from models import swin_transformer
from timm.models import create_model
from timm.utils import NativeScaler
from gplq.stage1_qat import model_converter as gplq_quantizer
from gplq.stage1_qat import calibration as gplq_calibration
from gplq.utils import engine as gplq_engine
from utils.torch_load_compat import torch_load_checkpoint

from gplq.stage2_ptq.quant_model import (
    quant_model, 
    set_quant_state, 
    compute_quantized_params
)
from timm.utils import AverageMeter
from utils import fgvc_datasets as gplq_fgvc_datasets
from timm.optim import create_optimizer
from timm.scheduler.scheduler_factory import CosineLRScheduler
from timm.loss import SoftTargetCrossEntropy

from torch.utils.data import Dataset

def print_gpu_memory(tag=""):
    if torch.cuda.is_available():
        print(f"[{tag}] GPU memory allocated: {torch.cuda.memory_allocated() / 1024**2:.2f} MB")
        print(f"[{tag}] GPU memory reserved: {torch.cuda.memory_reserved() / 1024**2:.2f} MB")

class FeatureDataset(Dataset):
    def __init__(self, X): self.X = X
    def __len__(self): return len(self.X)
    def __getitem__(self, item): return self.X[item]

class CompensationBlock(nn.Module):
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
    X = X.reshape(-1, X.size(-1)).float()
    Y = Y.reshape(-1, Y.size(-1)).float()
    X_add_one = torch.cat([X, torch.ones(size=[X.size(0), ], device=X.device).reshape(-1, 1)], dim=-1)
    X_add_one_T = X_add_one.t()
    try:
        W_overall = torch.linalg.pinv(X_add_one_T @ X_add_one) @ X_add_one_T @ Y
    except torch.linalg.LinAlgError:
        print(f"Warning: pseudo-inverse failed for block {block_id}; falling back to torch.linalg.solve.")
        W_overall = torch.linalg.solve(X_add_one_T @ X_add_one, X_add_one_T @ Y)
    W, b = W_overall[:-1, :], W_overall[-1, :]
    Y_pred = X @ W + b
    abs_loss = (Y - Y_pred).abs().mean()
    ss_tot = torch.sum((Y - Y.mean(dim=0)).pow(2))
    ss_res = torch.sum((Y - Y_pred).pow(2))
    r2_score = 1 - ss_res / ss_tot
    print(f'Block: {block_id}      abs: {abs_loss:.6f}      r2: {r2_score:.3f}')
    return W, b, r2_score

def get_lp_args_parser():
    """Add linear-probing-specific CLI arguments."""
    parser = argparse.ArgumentParser('GPLQ Linear Probing Args', add_help=False)
    parser.add_argument('--lp-epochs', type=int, default=100,
                        help='Epochs for linear probing [cite: 243]')
    parser.add_argument('--lp-batch-size', type=int, default=64,
                        help='Batch size for linear probing [cite: 243]')
    parser.add_argument('--lp-lr', type=float, default=1e-3,
                        help='Learning rate for linear probing [cite: 243]')
    parser.add_argument('--lp-warmup-epochs', type=int, default=10,
                        help='Warmup epochs for linear probing')
    parser.add_argument('--lp-weight-decay', type=float, default=0.0,
                        help='Weight decay for linear probing (usually 0 for LP)')
    parser.add_argument('--lp-lrmin', type=float, default=1e-8,
                        help='Min learning rate for linear probing scheduler')
    parser.add_argument('--lp-eval-last-n-epochs', type=int, default=10,
                        help='Evaluate only during the last N linear-probing epochs. Use <= 0 to evaluate every epoch.')
    return parser

def mark_trainable_parameters_linear_probing(model):
    """
    Freeze the backbone and keep only the classifier head trainable.
    """
    print("\n--- [Linear Probing] Freezing backbone and training the classifier head only ---")
    for p in model.parameters():
        p.requires_grad = False
    
    trainable_params = 0
    for name, p in model.named_parameters():
        if name.startswith('head'):
            p.requires_grad = True
            trainable_params += p.numel()
            print(f"  Unfreezing: {name} (size: {p.size()})")

    print(f"--- [Linear Probing] Total trainable parameters: {trainable_params} ---")

def train_one_epoch_linear_probe(
    model, criterion, data_loader, optimizer,
    device, epoch, loss_scaler,
    amp_autocast=suppress, clip_grad: float = None, 
    args=None,
    mixup_fn=None
):
    """
    Local training loop used for linear probing.
    Only passes (logits, targets) to the loss function.
    """
    losses_m = AverageMeter()
    model.train()

    for batch_idx, (samples, targets) in enumerate(tqdm(data_loader, desc=f"Epoch {epoch+1} LP Train")):
        
        samples = samples.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        
        if mixup_fn is not None:
            samples, targets = mixup_fn(samples, targets)

        with amp_autocast():
            outputs = model(samples)
            if isinstance(outputs, tuple):
                logits = outputs[1]
            else:
                logits = outputs
                
            loss = criterion(logits, targets)

        losses_m.update(loss.item(), samples.size(0))

        optimizer.zero_grad()
        if loss_scaler is not None:
            loss_scaler(loss, optimizer, clip_grad=clip_grad,
                        parameters=model.parameters(),
                        create_graph=False)
        else:
            loss.backward()
            if clip_grad is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
            optimizer.step()

        torch.cuda.synchronize()

    lrl = [param_group['lr'] for param_group in optimizer.param_groups]
    lr = sum(lrl) / len(lrl)
    print(f"Epoch: {epoch+1} Train Loss: {losses_m.avg:.4f} LR: {lr:.3e}")
    
    return {'loss': losses_m.avg}

def main():
    parser = argparse.ArgumentParser('GPLQ Stage 2 FGVC Linear Probing', 
                                     parents=[get_args_parser(), get_lp_args_parser()])
    
    # 
    # 
    data_set_action = None
    for action in parser._actions:
        if '--data-set' in action.option_strings:
            data_set_action = action
            break

    fgvc_choices = [
        "food101", "oxford-flowers102", "fgvc-aircraft", 
        "oxford-pets", "standford-cars"
    ]

    if data_set_action:
        data_set_action.choices = fgvc_choices
        data_set_action.default = 'food101'
        data_set_action.help = (
            f"FGVC dataset name. (Modified from base parser). "
            f"Choose from: {fgvc_choices}"
        )
        # print("Successfully modified '--data-set' argument for FGVC.")
    else:
        raise RuntimeError("Could not find inherited '--data-set' argument to modify.")
    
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
    prepare_stage2_output_dir(args, tag_prefix="stage2_fgvc")
    device = torch.device(args.device)
    
    amp_autocast = suppress
    if args.use_amp:
        print("Using Automatic Mixed Precision (AMP).")
        amp_autocast = torch.cuda.amp.autocast
    else:
        print("AMP is disabled.")

    if args.output_dir:
        print(f"[Stage2 FGVC] Run output directory: {args.output_dir}")
    
    print(f"\n--- Building FGVC dataset: {args.data_set} ---")
    dataset_train, dataset_val, data_loader_train, data_loader_val, nb_classes = \
        gplq_fgvc_datasets.build_fgvc_dataset(args)
    args.nb_classes = nb_classes

    print(f"\n--- 1. Building the Stage 1 (Act-QAT) model ---")
    print(f"Creating model: {args.model}")
    model = create_model(
        args.model,
        pretrained=False,
        num_classes=1000,
        drop_rate=args.drop,
        drop_path_rate=args.drop_path,
        return_feature_type='avg'
    )
    
    quant_params = {
        'nbits': args.abits, 'signed': not args.act_unsigned, 'offset': args.use_offset,
        'learned': not args.fixed_scale, 'mixpre': args.mixpre, 'channel_wise': args.act_channel_wise
    }
    print(f"Activation Quantization parameters: {quant_params}")
    
    print("Applying activation quantization structure...")
    model = gplq_quantizer.apply_quantization(
        model, input_quant_params=quant_params,
        skip_modules=('head',), channel_wise=quant_params['channel_wise']
    )
    model.to(device)
    
    print("Calibrating activation quantizers (Stage 1)...")
    gplq_calibration.calibrate_activation_quantizers(
        data_loader_val, model, device, args.output_dir, sample_iters=1
    )
    
    if args.resume:
        print(f"Loading Stage 1 (ImageNet) checkpoint from: {args.resume}")
        checkpoint = torch_load_checkpoint(args.resume, map_location='cpu')
        model.load_state_dict(checkpoint['model'], strict=False)
    else:
        raise ValueError("--resume is required to load a trained Stage 1 (ImageNet) W32A4 checkpoint.")

    print(f"\n--- 2. Starting linear probing on {args.data_set} ---")
    
    print(f"Resetting classifier head: 1000 -> {args.nb_classes}")
    model.reset_classifier(num_classes=args.nb_classes) #
    model.to(device)

    mark_trainable_parameters_linear_probing(model)
    
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lp_lr, 
        weight_decay=args.lp_weight_decay
    )
    lr_scheduler = CosineLRScheduler(
        optimizer,
        t_initial=args.lp_epochs,
        lr_min=args.lp_lrmin,
        warmup_lr_init=1e-7,
        warmup_t=args.lp_warmup_epochs
    )
    criterion = torch.nn.CrossEntropyLoss()
    loss_scaler = NativeScaler() if args.use_amp else None
    
    best_acc = 0.0
    best_model_state = None

    if args.lp_eval_last_n_epochs <= 0:
        eval_start_epoch = 0
        print("--- [Linear Probing] Evaluation will run every epoch ---")
    else:
        eval_start_epoch = args.lp_epochs - args.lp_eval_last_n_epochs
        print(f"--- [Linear Probing] Evaluation will start at epoch {eval_start_epoch + 1} out of {args.lp_epochs} total epochs (last {args.lp_eval_last_n_epochs} epochs). ---")

    for epoch in range(args.lp_epochs):
        print(f"--- Linear Probing Epoch {epoch+1}/{args.lp_epochs} ---")
        
        train_stats = train_one_epoch_linear_probe( # 
            model, criterion, data_loader_train, optimizer,
            device, epoch, loss_scaler,
            amp_autocast=amp_autocast, clip_grad=args.clip_grad,
            args=args,
            mixup_fn=None
        )
        
        lr_scheduler.step(epoch)

        if epoch >= eval_start_epoch:
            test_stats = gplq_engine.evaluate(
                data_loader_val, model, device, amp_autocast=amp_autocast
            )
            acc1 = test_stats['acc1']
            print(f"Linear Probing Epoch {epoch + 1} validation accuracy: Top-1 {acc1:.2f}%")

            if acc1 > best_acc:
                best_acc = acc1
                best_model_state = copy.deepcopy(model.state_dict())
                print(f"*** New best accuracy: {best_acc:.2f}% (Epoch {epoch + 1}) ***")
        else:
            pass

    if best_model_state:
        model.load_state_dict(best_model_state)
    print(f"Linear probing finished. Best W32A4-LP accuracy: {best_acc:.2f}%")

    print("\n=== Evaluating W32A4-LP (Act-QAT + Linear Probe) model ===")
    model.eval()
    act_quant_metrics = gplq_engine.evaluate(data_loader_val, model, device, amp_autocast=amp_autocast)
    act_quant_acc1 = act_quant_metrics['acc1']
    
    ptq_acc1 = 0.0
    comp_acc1 = 0.0
    ptq_to_comp_gain = 0.0
    
    if args.apply_weight_quant:
        print("\n=== 3. Applying weight quantization (PTQ) ===")
        
        base_model = copy.deepcopy(model)
        
        wq_params = {'n_bits': args.wbits, 'channel_wise': True}
        print(f"Weight Quantization (PTQ) parameters: {wq_params}")
        
        q_model = quant_model(model, weight_quant_params=wq_params)
        q_model.to(device)
        q_model.eval()
        
        print("Initializing weight quantizers...")
        set_quant_state(q_model, weight_quant=True)
        
        calib_data = None
        for images, _ in data_loader_train:
            calib_data = images.to(device)
            break
            
        with torch.no_grad(), amp_autocast():
            _ = q_model(calib_data)
        
        ptq_params = compute_quantized_params(q_model, local_rank=0, log_file=None)
        print(f'W{args.wbits}A{args.abits} PTQ model size: {ptq_params:.3f} MB')
        
        print("\n=== Evaluating W4A4-PTQ (W-PTQ + Act-QAT + LP) model ===")
        q_model.eval()
        ptq_metrics = gplq_engine.evaluate(data_loader_val, q_model, device, amp_autocast=amp_autocast)
        ptq_acc1 = ptq_metrics['acc1']
        
        if args.apply_compensation:
            print("\n=== 4. Applying linear compensation (QwT) ===")
            
            LINEAR_COMPENSATION_SAMPLES = args.compensation_samples
            print(f"Compensation sample count: {LINEAR_COMPENSATION_SAMPLES}")
            
            with torch.no_grad():
                output_t_cpu = []
                sample_count = 0
                for i, (image, _) in enumerate(tqdm(data_loader_train, desc="Extracting compensation features")):
                    image = image.to(device)
                    with amp_autocast():
                        t_out = q_model.forward_before_blocks(image)
                    output_t_cpu.append(t_out.detach().cpu())
                    sample_count += image.shape[0]
                    if sample_count >= LINEAR_COMPENSATION_SAMPLES:
                        break
                output_t = torch.cat(output_t_cpu, dim=0)[:LINEAR_COMPENSATION_SAMPLES]
                del output_t_cpu
            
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
                    feature_set.X = output_previous_cpu
                    block = current_layer.blocks[block_id]
                    base_block = current_base_layer.blocks[block_id]
                    
                    all_inputs, all_fp_outputs, all_quant_outputs = [], [], []
                    for i, t_out in enumerate(feature_loader):
                        t_out = t_out.to(device)
                        with torch.no_grad(), amp_autocast():
                            full_precision_out = base_block(t_out) # W32A4-LP
                            quant_out = block(t_out)          # W4A4-PTQ
                        all_inputs.append(t_out.cpu())
                        all_fp_outputs.append(full_precision_out.cpu())
                        all_quant_outputs.append(quant_out.cpu())
                    
                    t_out_tensor = torch.cat(all_inputs, dim=0).to(device)
                    fp_out_tensor = torch.cat(all_fp_outputs, dim=0).to(device)
                    quant_out_tensor = torch.cat(all_quant_outputs, dim=0).to(device)
                    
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
            
            model = q_model
            print("Compensated model is ready.")
            
            print("\n=== Evaluating W4A4-QwT (W-PTQ + QwT + LP) model ===")
            model.eval()
            comp_metrics = gplq_engine.evaluate(data_loader_val, model, device, amp_autocast=amp_autocast)
            comp_acc1 = comp_metrics['acc1']
            
            ptq_to_comp_gain = comp_acc1 - ptq_acc1
        
        else: # (if args.apply_compensation)
            model = q_model

    print("\n========================================================")
    print(f"GPLQ linear-probing evaluation summary ({args.data_set})")
    print(f"  Model: {args.model} (A{args.abits}-bit, W{args.wbits}-bit)")
    print(f"  Stage 1 Checkpoint: {args.resume}")
    print("--------------------------------------------------------")
    print(f"W32A4-LP (Act-QAT + Linear Probe) : Top-1 {act_quant_acc1:.2f}%")
    
    if args.apply_weight_quant:
        print(f"W4A4-PTQ (W-PTQ + LP)             : Top-1 {ptq_acc1:.2f}%")
        if args.apply_compensation:
            print(f"W4A4-QwT (W-PTQ + QwT + LP)     : Top-1 {comp_acc1:.2f}%")
            print("--------------------------------------------------------")
            print(f"QwT Top-1 improvement: {ptq_to_comp_gain:+.2f}%")
    print("========================================================")

    if args.output_dir:
        summary_path = os.path.join(args.output_dir, "results_summary.txt")
        lines = [
            f"dataset: {args.data_set}",
            f"model: {args.model}",
            f"stage1_checkpoint: {args.resume}",
            f"w32a4_lp_top1: {act_quant_acc1:.4f}",
        ]
        if args.apply_weight_quant:
            lines.append(f"w4a4_ptq_lp_top1: {ptq_acc1:.4f}")
        if args.apply_compensation:
            lines.append(f"w4a4_qwt_lp_top1: {comp_acc1:.4f}")
        with open(summary_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        print(f"[Stage2 FGVC] Summary written to: {summary_path}")

if __name__ == '__main__':
    main()
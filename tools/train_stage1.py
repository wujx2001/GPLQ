# main.py
# Copyright (c) 2015-present, Facebook, Inc.
# All rights reserved.
import argparse
import atexit
import datetime
import numpy as np
import sys
import time
import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
import json
import os
from pathlib import Path
import yaml
from contextlib import suppress

from timm.models import create_model
from timm.loss import LabelSmoothingCrossEntropy
from timm.scheduler import create_scheduler
from timm.optim import create_optimizer
from timm.utils import NativeScaler

# =============================================================================
# =============================================================================
from models import swin_transformer
from models import vision_transformer

from utils import datasets, samplers
from utils.torch_load_compat import torch_load_checkpoint
from utils import distributed as dist_utils
from utils import logging as log_utils
from torchvision import datasets as tv_datasets

from gplq.stage1_qat import model_converter, calibration, losses, pca
from gplq.utils import engine

def get_args_parser():
    """
    Argument parser that keeps the original training interface intact.
    """
    parser = argparse.ArgumentParser('GPLQ Framework Training Script', add_help=False)
    
    # --- Batch Size and Epochs ---
    parser.add_argument('--batch-size', default=64, type=int)
    parser.add_argument('--epochs', default=300, type=int)

    # --- Model parameters ---
    parser.add_argument('--model', default='deit_base_patch16_224', type=str, metavar='MODEL', help='Name of model to train')
    parser.add_argument('--input-size', default=224, type=int, help='images input size')
    parser.add_argument('--drop', type=float, default=0.0, metavar='PCT', help='Dropout rate (default: 0.)')
    parser.add_argument('--drop-path', type=float, default=0.1, metavar='PCT', help='Drop path rate (default: 0.1)')

    # --- Optimizer parameters ---
    parser.add_argument('--opt', default='adamw', type=str, metavar='OPTIMIZER', help='Optimizer (default: "adamw"')
    parser.add_argument('--opt-eps', default=1e-8, type=float, metavar='EPSILON', help='Optimizer Epsilon (default: 1e-8)')
    parser.add_argument('--opt-betas', default=None, type=float, nargs='+', metavar='BETA', help='Optimizer Betas (default: None, use opt default)')
    parser.add_argument('--clip-grad', type=float, default=None, metavar='NORM', help='Clip gradient norm (default: None, no clipping)')
    parser.add_argument('--momentum', type=float, default=0.9, metavar='M', help='SGD momentum (default: 0.9)')
    parser.add_argument('--weight-decay', type=float, default=0.05, help='weight decay (default: 0.05)')
    
    # --- Learning rate schedule parameters ---
    parser.add_argument('--sched', default='cosine', type=str, metavar='SCHEDULER', help='LR scheduler (default: "cosine"')
    parser.add_argument('--lr', type=float, default=5e-4, metavar='LR', help='learning rate (default: 5e-4)')
    parser.add_argument('--warmup-lr', type=float, default=1e-6, metavar='LR', help='warmup learning rate (default: 1e-6)')
    parser.add_argument('--min-lr', type=float, default=1e-5, metavar='LR', help='lower lr bound for cyclic schedulers that hit 0 (1e-5)')
    parser.add_argument('--warmup-epochs', type=int, default=5, metavar='N', help='epochs to warmup LR, if scheduler supports')
    parser.add_argument('--decay-epochs', type=float, default=30, metavar='N', help='epoch interval to decay LR')
    parser.add_argument('--cooldown-epochs', type=int, default=10, metavar='N', help='epochs to cooldown LR at min_lr, after cyclic schedule ends')
    parser.add_argument('--patience-epochs', type=int, default=10, metavar='N', help='patience epochs for Plateau LR scheduler')
    parser.add_argument('--decay-rate', '--dr', type=float, default=0.1, metavar='RATE', help='LR decay rate')
    
    # --- Augmentation and Regularization parameters ---
    parser.add_argument('--color-jitter', type=float, default=0.4, metavar='PCT', help='Color jitter factor (default: 0.4)')
    parser.add_argument('--aa', type=str, default='rand-m9-mstd0.5-inc1', metavar='NAME', help='Use AutoAugment policy.')
    parser.add_argument('--smoothing', type=float, default=0.1, help='Label smoothing (default: 0.1)')
    parser.add_argument('--train-interpolation', type=str, default='bicubic', help='Training interpolation')
    parser.add_argument('--repeated-aug', action='store_true')
    parser.add_argument('--no-repeated-aug', action='store_false', dest='repeated_aug')
    parser.set_defaults(repeated_aug=False)
    
    # --- Random Erase params ---
    parser.add_argument('--reprob', type=float, default=0.25, metavar='PCT', help='Random erase prob (default: 0.25)')
    parser.add_argument('--remode', type=str, default='pixel', help='Random erase mode (default: "pixel")')
    parser.add_argument('--recount', type=int, default=1, help='Random erase count (default: 1)')
    parser.add_argument('--resplit', action='store_true', default=False, help='Do not random erase first (clean) augmentation split')

    # --- Mixup params ---
    parser.add_argument('--mixup', type=float, default=0.8, help='mixup alpha, mixup enabled if > 0.')
    parser.add_argument('--cutmix', type=float, default=1.0, help='cutmix alpha, cutmix enabled if > 0.')
    parser.add_argument('--cutmix-minmax', type=float, nargs='+', default=None, help='cutmix min/max ratio')
    parser.add_argument('--mixup-prob', type=float, default=1.0, help='Probability of performing mixup or cutmix')
    parser.add_argument('--mixup-switch-prob', type=float, default=0.5, help='Probability of switching to cutmix')
    parser.add_argument('--mixup-mode', type=str, default='batch', help='How to apply mixup/cutmix params.')

    # --- Distillation parameters ---
    parser.add_argument('--teacher-model', default='regnety_160', type=str, metavar='MODEL', help='Name of teacher model to use')
    parser.add_argument('--distillation-type', default='none', choices=['none', 'soft', 'hard', 'tcs'], type=str, help="Distillation type")
    parser.add_argument('--distillation-alpha', default=0.5, type=float, help="Weight of distillation loss")
    parser.add_argument('--distillation-tau', default=1.0, type=float, help="Temperature for soft distillation")

    # --- TCS-specific parameters ---
    parser.add_argument('--pca_params', default='', type=str, 
                        help="Path to pre-computed PCA parameters. If empty, will auto-generate and save.")
    parser.add_argument('--pca-components', default=128, type=int,
                        help="Number of components for PCA (used only when auto-generating).")
    parser.add_argument('--pca-save-dir', default='teacher_thing', type=str,
                        help="Directory to save/load auto-generated PCA params.")
    parser.add_argument('--pca-dataset', default='val', choices=['train', 'val'],
                        help="Dataset to use for PCA generation (train or val). 'train' is recommended for rigor.")
    parser.add_argument('--pca-samples', default=10000, type=int,
                        help="Number of samples to use for PCA (if pca-dataset='train').")

    # --- Checkpoint and Finetuning ---
    parser.add_argument('--finetune', default='', help='Finetune from a checkpoint')
    parser.add_argument('--resume', default='', help='Resume from a checkpoint')
    
    # --- Dataset parameters ---
    parser.add_argument('--data-path', default='/datasets01/imagenet_full_size/061417/', type=str, help='dataset path')
    parser.add_argument('--data-set', default='IMNET', choices=['CIFAR', 'IMNET', 'INAT', 'INAT19'], type=str, help='Image Net dataset path')
    parser.add_argument('--inat-category', default='name', choices=['kingdom', 'phylum', 'class', 'order', 'supercategory', 'family', 'genus', 'name'], type=str, help='semantic granularity')
    parser.add_argument(
        '--eval-crop-pct',
        default=None,
        type=float,
        help='Override evaluation crop_pct. Example: 0.875 gives Resize(256)+CenterCrop(224) for 224 inputs.',
    )
    
    # --- Environment and IO ---
    parser.add_argument('--output_dir', default='', help='Path where to save, empty for no saving')
    parser.add_argument('--device', default='cuda', help='device to use for training / testing')
    parser.add_argument('--seed', default=0, type=int)
    parser.add_argument('--start_epoch', default=0, type=int, metavar='N', help='start epoch')
    parser.add_argument('--eval', action='store_true', help='Perform evaluation only')
    parser.add_argument('--dist-eval', action='store_true', default=False, help='Enabling distributed evaluation')
    parser.add_argument('--num_workers', default=10, type=int)
    parser.add_argument('--pin-mem', action='store_true', help='Pin CPU memory in DataLoader for more efficient transfer to GPU.')
    parser.set_defaults(pin_mem=True)

    # --- Quantization parameters ---
    parser.add_argument('--wbits', default=-1, type=int, help="Weight bit-width, -1 for full-precision")
    parser.add_argument('--abits', default=-1, type=int, help="Activation bit-width, -1 for full-precision")
    parser.add_argument('--act-channel-wise', action='store_true', default=False, help='Use channel-wise quantization for activations')
    parser.add_argument('--act-unsigned', action='store_true', default=False, help='Using unsigned activations')
    parser.add_argument('--use-offset', action='store_true', default=False, help='Using offset for quantization')
    parser.add_argument('--fixed-scale', action='store_true', default=False, help='Use calibrated but non-learnable scale and offset')
    parser.add_argument('--mixpre', action='store_true', default=False, help='Whether to learn the bit-width (if supported by layer)')
    
    # --- AMP (Automatic Mixed Precision) ---
    parser.add_argument('--use-amp', action='store_true', default=True, help='Enable Automatic Mixed Precision (AMP)')
    parser.add_argument('--no-use-amp', action='store_false', dest='use_amp', help='Disable AMP')

    # --- Distributed training parameters ---
    parser.add_argument('--world_size', default=1, type=int, help='number of distributed processes')
    parser.add_argument('--dist_url', default='env://', help='url used to set up distributed training')

    # --- Mid-epoch validation (trend during 1-epoch / short runs) ---
    parser.add_argument(
        '--eval-steps',
        type=str,
        default='',
        help='Within each epoch, run full val set after these 1-based training steps (batches). '
        'Space or comma separated, e.g. "10 100 1000 10000". If empty, uses env EVAL_STEPS.',
    )
    parser.add_argument(
        '--act-init-sample-iters',
        type=int,
        default=1,
        help='Number of batches used to initialize activation quantizers before Stage 1 QAT.',
    )
    parser.add_argument(
        '--act-init-split',
        type=str,
        default='train_eval',
        choices=['train', 'val', 'train_eval'],
        help='Dataset split used for pre-QAT activation initialization.',
    )
    
    return parser

class _TeeIO:
    """Duplicate writes to multiple text streams (for output.txt under run directory)."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)
            s.flush()

    def flush(self):
        for s in self.streams:
            s.flush()

_log_file_handle = None

def _setup_output_txt_tee(args):
    """
    Write full training log to <output_dir>/output.txt (same folder as checkpoint yaml).
    Only rank 0 in distributed training, to avoid corrupted interleaved logs.
    """
    global _log_file_handle
    if not getattr(args, "output_dir", None):
        return
    if not dist_utils.is_main_process():
        return
    log_path = Path(args.output_dir) / "output.txt"
    _log_file_handle = open(log_path, "w", encoding="utf-8", errors="replace")

    sys.stdout = _TeeIO(sys.__stdout__, _log_file_handle)
    sys.stderr = _TeeIO(sys.__stderr__, _log_file_handle)

    def _cleanup():
        global _log_file_handle
        sys.stdout = sys.__stdout__
        sys.stderr = sys.__stderr__
        if _log_file_handle is not None:
            _log_file_handle.close()
            _log_file_handle = None

    atexit.register(_cleanup)

def _parse_eval_steps_spec(spec: str):
    """Parse '10 100,1000' -> {10, 100, 1000}; empty -> None."""
    if spec is None:
        return None
    s = str(spec).strip()
    if not s:
        return None
    out = set()
    for tok in s.replace(",", " ").split():
        tok = tok.strip()
        if tok:
            out.add(int(tok))
    return out if out else None


def build_act_init_loader(args, dataset_train, dataset_val):
    split = getattr(args, "act_init_split", "val")
    if split == "val":
        dataset_init = dataset_val
    elif split == "train":
        dataset_init = dataset_train
    elif split == "train_eval":
        if args.data_set != "IMNET":
            raise ValueError("--act-init-split=train_eval is only supported for IMNET.")
        root = os.path.join(args.data_path, "train")
        dataset_init = tv_datasets.ImageFolder(
            root,
            transform=datasets.build_transform(is_train=False, args=args),
        )
    else:
        raise ValueError(f"Unsupported act_init_split={split}")

    return torch.utils.data.DataLoader(
        dataset_init,
        sampler=torch.utils.data.SequentialSampler(dataset_init),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=False,
    )

def main(args):
    # =============================================================================
    # =============================================================================
    dist_utils.init_distributed_mode(args)
    _setup_output_txt_tee(args)
    print(args)
    device = torch.device(args.device)

    seed = args.seed + dist_utils.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    cudnn.benchmark = True

    # =============================================================================
    # =============================================================================
    dataset_train, args.nb_classes = datasets.build_dataset(is_train=True, args=args)
    dataset_val, _ = datasets.build_dataset(is_train=False, args=args)

    sampler_train = torch.utils.data.DistributedSampler(
        dataset_train, num_replicas=dist_utils.get_world_size(), rank=dist_utils.get_rank(), shuffle=True
    )
    sampler_val = torch.utils.data.SequentialSampler(dataset_val) if not args.dist_eval else \
                  torch.utils.data.DistributedSampler(dataset_val, shuffle=False)

    data_loader_train = torch.utils.data.DataLoader(
        dataset_train, sampler=sampler_train, batch_size=args.batch_size,
        num_workers=args.num_workers, pin_memory=args.pin_mem, drop_last=True,
    )
    data_loader_val = torch.utils.data.DataLoader(
        dataset_val, sampler=sampler_val, batch_size=int(2 * args.batch_size),
        num_workers=args.num_workers, pin_memory=args.pin_mem, drop_last=False
    )

    # =============================================================================
    # =============================================================================
    print(f"Creating student model: {args.model}")
    model = create_model(
        args.model, pretrained=False, num_classes=args.nb_classes,
        drop_rate=args.drop, drop_path_rate=args.drop_path,
        return_feature_type='avg'
    )

    if args.finetune:
        print(f"Loading finetune weights from: {args.finetune}")
        checkpoint = torch_load_checkpoint(args.finetune, map_location='cpu')
        model.load_state_dict(checkpoint['model'], strict=False)

    # =============================================================================
    # =============================================================================
    if args.abits > 0:
        quant_params = {
            'nbits': args.abits, 'signed': not args.act_unsigned, 'offset': args.use_offset,
            'learned': not args.fixed_scale, 'mixpre': args.mixpre, 'channel_wise': args.act_channel_wise
        }
        print(f"Quantization parameters: {quant_params}")
        
        print("Applying quantization to the model...")
        model = model_converter.apply_quantization(
            model, input_quant_params=quant_params,
            skip_modules=('head',),
            channel_wise=quant_params['channel_wise']
        )
    

    print("\n" + "="*50)
    print("Activation Quantization Configuration Summary:")
    print(f"Default bits: {args.abits}, Default channel-wise: {args.act_channel_wise}")
    print("-"*50)
    
    from gplq.stage1_qat.layers import QuantAct, QuantMatMul
    
    total_quant_act = 0
    total_quant_matmul = 0
    
    for name, module in model.named_modules():
        if isinstance(module, QuantAct):
            print(f"[QuantAct] {name}: {module.extra_repr()}")
            total_quant_act += 1
        elif isinstance(module, QuantMatMul):
            print(f"[QuantMatMul] {name}:")
            print(f"  - quant_a: {module.quant_a.extra_repr()}")
            print(f"  - quant_b: {module.quant_b.extra_repr()}")
            total_quant_matmul += 1
            
    print("-"*50)
    print(f"Total QuantAct modules found: {total_quant_act}")
    print(f"Total QuantMatMul modules found: {total_quant_matmul}")
    print("="*50 + "\n")

    model.to(device)
    print("Model moved to device.")
    
    output_dir = Path(args.output_dir)
    if args.output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        
    if args.resume == '' and args.abits > 0:
        print("Starting quantization scale calibration...")
        print(
            f"Activation init config: split={args.act_init_split}, "
            f"sample_iters={args.act_init_sample_iters}"
        )
        act_init_loader = build_act_init_loader(args, dataset_train, dataset_val)
        calibration.calibrate_activation_quantizers(
            act_init_loader,
            model,
            device,
            output_dir,
            sample_iters=args.act_init_sample_iters,
        )
        print(f"Calibration finished. Scales saved to {output_dir / 'scales.txt'}")

# =============================================================================
# =============================================================================
    teacher_model = None
    if args.distillation_type == 'tcs':
        print(f"Creating teacher model: {args.teacher_model}")
        teacher_model = create_model(
            args.teacher_model,
            pretrained=False,
            num_classes=args.nb_classes,
            return_feature_type='avg'
        )

        if not args.finetune:
            raise ValueError("TCS distillation requires a checkpoint path via --finetune to load teacher weights.")
        
        print(f"Loading weights for teacher model from: {args.finetune}")
        checkpoint = torch_load_checkpoint(args.finetune, map_location='cpu')
        teacher_model.load_state_dict(checkpoint['model'], strict=False)

        teacher_model.to(device)
        teacher_model.eval()

        # =====================================================================
        # =====================================================================
        pca_whitener = pca.PCAWhitening()
        
        pca_path = args.pca_params
        if not pca_path:
            pca_save_dir = Path(args.pca_save_dir) / args.teacher_model / f'dim_{args.pca_components}'
            pca_save_dir.mkdir(parents=True, exist_ok=True)
            pca_path = pca_save_dir / 'pca_params.pth'
            print(f"--pca_params not set. Using auto-generated path: {pca_path}")
        else:
            pca_path = Path(pca_path)
            print(f"Using provided PCA path: {pca_path}")

        if pca_path.exists():
            print(f"Found existing PCA parameters.")
            pca_whitener.load_params(pca_path)
        else:
            print(f"PCA parameters not found at {pca_path}. Generating...")
            
            if dist_utils.is_main_process():
    
                if args.pca_dataset == 'train':
                    print(f"Using data_loader_train to sample approx. {args.pca_samples} images for PCA...")
                    loader_for_pca = data_loader_train
                    max_samples_for_pca = args.pca_samples
                else:
                    print("Using data_loader_val (full) for PCA...")
                    loader_for_pca = data_loader_val
                    max_samples_for_pca = float('inf')
    
                teacher_features = pca.generate_teacher_features(
                    teacher_model,
                    loader_for_pca,
                    device,
                    max_samples=max_samples_for_pca
                )
    
                pca_whitener.fit(
                    teacher_features,
                    n_components=args.pca_components,
                    save_path=pca_path
                )
            
            if args.distributed:
                print(f"Rank {dist_utils.get_rank()} waiting at barrier for PCA file...")
                torch.distributed.barrier()
            
            if pca_whitener.mean is None:
                pca_whitener.load_params(pca_path)

        print("PCA parameters successfully loaded by all processes.")
        
        base_criterion = torch.nn.CrossEntropyLoss()
        criterion = losses.SwinDistillationTCSLoss(
            base_criterion, teacher_model, args.distillation_type,
            args.distillation_alpha, args.distillation_tau, pca_whitener=pca_whitener
        )
    else:
        criterion = LabelSmoothingCrossEntropy(smoothing=args.smoothing) if args.smoothing > 0 else torch.nn.CrossEntropyLoss()
    

    model_without_ddp = model
    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu], find_unused_parameters=True)
        model_without_ddp = model.module
    
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print('Number of trainable params:', n_parameters)

    optimizer = create_optimizer(args, model_without_ddp)
    lr_scheduler, _ = create_scheduler(args, optimizer)

    amp_autocast = suppress
    loss_scaler = None
    if args.use_amp:
        print("Using Automatic Mixed Precision (AMP).")
        amp_autocast = torch.cuda.amp.autocast
        loss_scaler = NativeScaler()
    else:
        print("AMP is disabled.")

    # =============================================================================
    # =============================================================================
    if args.resume:
        print(f"Resuming from checkpoint: {args.resume}")
        checkpoint = torch_load_checkpoint(args.resume, map_location='cpu')
        model_without_ddp.load_state_dict(checkpoint['model'], strict=False)
        if not args.eval:
            optimizer.load_state_dict(checkpoint['optimizer'])
            lr_scheduler.load_state_dict(checkpoint['lr_scheduler'])
            args.start_epoch = checkpoint['epoch'] + 1
            if 'scaler' in checkpoint and loss_scaler is not None:
                loss_scaler.load_state_dict(checkpoint['scaler'])
        lr_scheduler.step(args.start_epoch)

    if args.eval:
        test_stats = engine.evaluate(data_loader_val, model, device, amp_autocast=amp_autocast)
        print(f"Accuracy of the network on the {len(dataset_val)} test images: {test_stats['acc1']:.1f}%")
        return

    eval_spec = (getattr(args, "eval_steps", "") or "").strip()
    if not eval_spec:
        eval_spec = (os.environ.get("EVAL_STEPS") or "").strip()
    mid_eval_steps = _parse_eval_steps_spec(eval_spec)
    mid_eval_cb = None
    if mid_eval_steps:
        n_batches = len(data_loader_train)
        non_positive = sorted(x for x in mid_eval_steps if x < 1)
        mid_eval_steps = {x for x in mid_eval_steps if x >= 1}
        unreachable = sorted(x for x in mid_eval_steps if x > n_batches)
        if dist_utils.is_main_process():
            if non_positive:
                print(f"[eval-steps] Warning: ignored non-positive steps {non_positive}")
            if not mid_eval_steps:
                print("[eval-steps] No valid steps left after filtering; disabled.")
            else:
                print(
                    f"[eval-steps] Will run validation after steps {sorted(mid_eval_steps)} "
                    f"(1-based batch index within each epoch; per-rank len(train_loader)={n_batches})."
                )
            if unreachable:
                print(
                    f"[eval-steps] Warning: steps {unreachable} exceed batches per epoch ({n_batches}); "
                    "they will not run."
                )
            if mid_eval_steps and args.output_dir:
                header_p = Path(args.output_dir) / "eval_by_step.txt"
                if not header_p.exists():
                    with header_p.open("w", encoding="utf-8") as hf:
                        hf.write(
                            "# mid-epoch validation; columns: epoch= step= acc1= acc5= loss=\n"
                        )

        def _mid_eval_cb(step_1based: int, epoch: int):
            was_training = model.training
            model.eval()
            if teacher_model is not None:
                teacher_model.eval()
            try:
                test_stats = engine.evaluate(
                    data_loader_val, model, device, amp_autocast=amp_autocast
                )
            finally:
                if was_training:
                    model.train()
            if dist_utils.is_main_process():
                line = (
                    f"epoch={epoch} step={step_1based} acc1={test_stats['acc1']:.3f} "
                    f"acc5={test_stats['acc5']:.3f} loss={test_stats['loss']:.4f}"
                )
                print(f"[eval-by-step] {line}", flush=True)
                if args.output_dir:
                    with (Path(args.output_dir) / "eval_by_step.txt").open(
                        "a", encoding="utf-8"
                    ) as f:
                        f.write(line + "\n")
                    rec = {
                        "epoch": int(epoch),
                        "step": int(step_1based),
                        "acc1": float(test_stats["acc1"]),
                        "acc5": float(test_stats["acc5"]),
                        "loss": float(test_stats["loss"]),
                    }
                    with (Path(args.output_dir) / "eval_by_step.jsonl").open(
                        "a", encoding="utf-8"
                    ) as f:
                        f.write(json.dumps(rec) + "\n")
            if args.distributed and torch.distributed.is_initialized():
                torch.distributed.barrier()

        mid_eval_cb = _mid_eval_cb if mid_eval_steps else None

    # =============================================================================
    # =============================================================================
    print(f"Start training for {args.epochs} epochs")
    start_time = time.time()
    max_accuracy = 0.0

    for epoch in range(args.start_epoch, args.epochs):
        if args.distributed:
            data_loader_train.sampler.set_epoch(epoch)

        train_stats = engine.train_one_epoch(
            model, criterion, data_loader_train, optimizer,
            device, epoch, loss_scaler,
            amp_autocast=amp_autocast, clip_grad=args.clip_grad,
            teacher_model=teacher_model,
            mid_eval_steps=mid_eval_steps if mid_eval_steps else None,
            mid_eval_callback=mid_eval_cb,
        )
        
        lr_scheduler.step(epoch)

        test_stats = engine.evaluate(data_loader_val, model, device, amp_autocast=amp_autocast)
        print(f"Accuracy on test set: {test_stats['acc1']:.1f}%")
        
        if max_accuracy < test_stats["acc1"]:
            max_accuracy = test_stats["acc1"]
            if args.output_dir:
                checkpoint_path = output_dir / 'best_checkpoint.pth'
                save_dict = {
                    'model': model_without_ddp.state_dict(), 'epoch': epoch, 'args': args,
                    'optimizer': optimizer.state_dict(), 'lr_scheduler': lr_scheduler.state_dict(),
                }
                if loss_scaler is not None:
                    save_dict['scaler'] = loss_scaler.state_dict()
                dist_utils.save_on_master(save_dict, checkpoint_path)
            
        print(f'Max accuracy: {max_accuracy:.2f}%')
        
        log_stats = {**{f'train_{k}': v for k, v in train_stats.items()},
                     **{f'test_{k}': v for k, v in test_stats.items()},
                     'epoch': epoch, 'n_parameters': n_parameters}

        if args.output_dir and dist_utils.is_main_process():
            with (output_dir / "log.txt").open("a") as f:
                f.write(json.dumps(log_stats) + "\n")
            
            checkpoint_path = output_dir / 'checkpoint.pth'
            save_dict = {
                'model': model_without_ddp.state_dict(), 'epoch': epoch, 'args': args,
                'optimizer': optimizer.state_dict(), 'lr_scheduler': lr_scheduler.state_dict(),
            }
            if loss_scaler is not None:
                save_dict['scaler'] = loss_scaler.state_dict()
            dist_utils.save_on_master(save_dict, checkpoint_path)

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print(f'Training time {total_time_str}')

if __name__ == '__main__':
    parser = argparse.ArgumentParser('GPLQ Framework Main Script', parents=[get_args_parser()])
    args = parser.parse_args()
    if args.output_dir:
        args.output_dir = os.path.join(args.output_dir, 
            f'model_{args.model}_abits_{args.abits}_lr_{args.lr}_alpha_{args.distillation_alpha}_{datetime.datetime.now().strftime("%Y%m%d-%H%M%S")}'
        )
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
        
        with open(Path(args.output_dir) / 'hyperparameters.yaml', 'w') as f:
            yaml.dump(vars(args), f, default_flow_style=False)
            
    main(args)

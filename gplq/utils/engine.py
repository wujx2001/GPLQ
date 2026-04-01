import math
import sys
from typing import Callable, Iterable, Optional, Set
import torch
from contextlib import suppress

from timm.utils import accuracy, ModelEma, dispatch_clip_grad
from timm.models import model_parameters

from utils import logging as utils_logging
from utils import distributed as utils_dist

def train_one_epoch(model: torch.nn.Module, criterion, data_loader: Iterable, optimizer: torch.optim.Optimizer,
                    device: torch.device, epoch: int, loss_scaler,
                    amp_autocast=suppress, clip_grad: Optional[float] = None,
                    teacher_model: Optional[torch.nn.Module] = None,
                    debug_steps: Optional[int] = None,
                    mid_eval_steps: Optional[Set[int]] = None,
                    mid_eval_callback: Optional[Callable[[int, int], None]] = None):
    """
    Unified training function for one epoch.
    """
    model.train()
    if teacher_model:
        teacher_model.eval()

    metric_logger = utils_logging.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', utils_logging.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = f'Epoch: [{epoch}]'
    print_freq = 10

    second_order = hasattr(optimizer, 'is_second_order') and optimizer.is_second_order

    # =============================================================================
    # =============================================================================
    for i, data_batch in enumerate(metric_logger.log_every(data_loader, print_freq, header)):
        if debug_steps and i >= debug_steps:
            print(f"--- Debug mode: stopping epoch after {debug_steps} steps. ---")
            break

        if len(data_batch) == 3:
            samples, targets, indices = data_batch
            use_indices = True
        else:
            samples, targets = data_batch
            indices = None
            use_indices = False

        samples = samples.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        with amp_autocast():
            outputs = model(samples)
            
            loss_args = (samples, outputs, targets)
            if use_indices:
                loss_args += (indices,)
            
            loss = criterion(*loss_args)
            
        loss_value = loss.item()

        if not math.isfinite(loss_value):
            print(f"Loss is {loss_value}, stopping training")
            sys.exit(1)

        optimizer.zero_grad()
        if loss_scaler is not None:
            loss_scaler(loss, optimizer, clip_grad=clip_grad, clip_mode='norm',
                        parameters=model_parameters(model, exclude_head='agc' in 'norm'),
                        create_graph=second_order)
        else:
            loss.backward(create_graph=second_order)
            if clip_grad is not None:
                dispatch_clip_grad(model_parameters(model, exclude_head='agc' in 'norm'),
                                   value=clip_grad, mode='norm')
            optimizer.step()

        metric_logger.update(loss=loss_value)
        metric_logger.update(lr=optimizer.param_groups[0]["lr"])

        # Mid-epoch validation at selected 1-based batch indices (same index on every rank).
        cur_step = i + 1
        if (
            mid_eval_steps
            and cur_step in mid_eval_steps
            and mid_eval_callback is not None
        ):
            mid_eval_callback(cur_step, epoch)

    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}
@torch.no_grad()
def evaluate(data_loader, model, device, amp_autocast=suppress):
    """
    Unified evaluation function.
    """
    criterion = torch.nn.CrossEntropyLoss()
    metric_logger = utils_logging.MetricLogger(delimiter="  ")
    header = 'Test:'
    model.eval()

    for data_batch in metric_logger.log_every(data_loader, 10, header):
        if len(data_batch) == 3:
            images, target, _ = data_batch
        else:
            images, target = data_batch
            
        images = images.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)

        with amp_autocast():
            outputs = model(images)
            # The model forward pass in training mode might return a tuple (feature, logits)
            # Ensure we get the logits for loss calculation.
            if isinstance(outputs, tuple):
                logits = outputs[1]
            else:
                logits = outputs
            loss = criterion(logits, target)

        acc1, acc5 = accuracy(logits, target, topk=(1, 5))
        batch_size = images.shape[0]
        metric_logger.update(loss=loss.item())
        metric_logger.meters['acc1'].update(acc1.item(), n=batch_size)
        metric_logger.meters['acc5'].update(acc5.item(), n=batch_size)

    metric_logger.synchronize_between_processes()
    print(f'* Acc@1 {metric_logger.acc1.global_avg:.3f} Acc@5 {metric_logger.acc5.global_avg:.3f} loss {metric_logger.loss.global_avg:.3f}')
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}
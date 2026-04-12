import copy
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from torch.nn import Parameter
from mmengine.hooks import Hook
from mmengine.model import is_model_wrapper

from gplq.stage1_qat.layers import QuantAct
from gplq.stage2_ptq.quant_modules import QuantConv2d, QuantLinear
from mmdet.registry import HOOKS

from .quantization import apply_gplq_ptq, apply_gplq_qat, set_weight_quant_state


def _unwrap_model(model):
    return model.module if is_model_wrapper(model) else model


def _extract_state_dict(checkpoint: Dict) -> Dict[str, torch.Tensor]:
    if 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    elif 'model' in checkpoint:
        state_dict = checkpoint['model']
    else:
        state_dict = checkpoint

    if not isinstance(state_dict, dict):
        raise TypeError(f'Unexpected checkpoint payload type: {type(state_dict)!r}')

    if any(key.startswith('module.') for key in state_dict):
        state_dict = {
            (key[7:] if key.startswith('module.') else key): value
            for key, value in state_dict.items()
        }
    return state_dict


def _materialize_quant_act_params_from_state_dict(
        model: nn.Module, state_dict: Dict[str, torch.Tensor]) -> int:
    materialized = 0
    for name, module in model.named_modules():
        if not isinstance(module, QuantAct):
            continue

        alpha_key = f'{name}.alpha'
        beta_key = f'{name}.beta'
        module_device = module.nbits.device

        if module.channel_wise and module.alpha is None and alpha_key in state_dict:
            alpha_tensor = state_dict[alpha_key]
            module.alpha = Parameter(
                torch.zeros(
                    alpha_tensor.shape,
                    device=module_device,
                    dtype=alpha_tensor.dtype),
                requires_grad=module.learned)
            materialized += 1

        if module.offset and getattr(module, 'beta', None) is None and beta_key in state_dict:
            beta_tensor = state_dict[beta_key]
            module.beta = Parameter(
                torch.zeros(
                    beta_tensor.shape,
                    device=module_device,
                    dtype=beta_tensor.dtype),
                requires_grad=module.learned)

    return materialized


def _get_runner_dataloader(runner, split: str):
    direct = getattr(runner, f'{split}_dataloader', None)
    if direct is not None:
        return direct
    loop = getattr(runner, f'{split}_loop', None)
    if loop is not None:
        return getattr(loop, 'dataloader', None)
    return None


def _iter_quant_acts(model):
    for module in model.modules():
        if isinstance(module, QuantAct):
            yield module


def _reset_activation_collectors(model):
    for module in _iter_quant_acts(model):
        module.act_samples = []
        module.init_state.zero_()


def _flatten_channelwise_samples(module: QuantAct) -> None:
    if not getattr(module, 'channel_wise', False):
        return
    if not module.act_samples:
        return

    normalized = []
    for sample in module.act_samples:
        if sample.dim() <= 1:
            normalized.append(sample.reshape(-1, 1))
            continue

        channel_dim = module._determine_channel_dim(sample.dim())
        if channel_dim is None:
            normalized.append(sample.flatten().reshape(-1, 1))
            continue
        if channel_dim < 0:
            channel_dim += sample.dim()

        dims_permute = list(range(sample.dim()))
        dims_permute.pop(channel_dim)
        dims_permute.append(channel_dim)
        normalized.append(sample.permute(*dims_permute).reshape(-1, sample.shape[channel_dim]))

    module.act_samples = normalized


def _initialize_activation_collectors(model, device: torch.device):
    initialized = 0
    for module in _iter_quant_acts(model):
        if module.act_samples:
            _flatten_channelwise_samples(module)
            module.initialize_scale_offset(device)
            initialized += 1
    return initialized


def _dump_quant_scales(model, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open('w') as handle:
        for name, module in model.named_modules():
            if not isinstance(module, QuantAct):
                continue
            if module.alpha is None:
                continue
            target_idx = int(module.nbits.item()) - 2
            if target_idx < 0 or target_idx >= module.alpha.shape[0]:
                continue
            if getattr(module, 'channel_wise', False):
                alpha = module.alpha.data[target_idx]
                handle.write(
                    f'{name}: alpha_mean={alpha.mean().item():.6f} '
                    f'alpha_std={alpha.std().item():.6f}\n')
            else:
                handle.write(
                    f'{name}: alpha={module.alpha.data[target_idx].item():.6f}\n')


def _initialize_weight_quantizers(model: nn.Module) -> int:
    initialized = 0
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, (QuantConv2d, QuantLinear)):
                module.weight_quantizer(module.weight)
                initialized += 1
    return initialized


def _backbone_embed(backbone: nn.Module,
                    images: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
    x, hw_shape = backbone.patch_embed(images)
    if getattr(backbone, 'use_abs_pos_embed', False):
        x = x + backbone.absolute_pos_embed
    x = backbone.drop_after_pos(x)
    return x, hw_shape


def _forward_to_swin_block_input(backbone: nn.Module, images: torch.Tensor,
                                 stage_idx: int,
                                 block_idx: int) -> Tuple[torch.Tensor, Tuple[int, int]]:
    x, hw_shape = _backbone_embed(backbone, images)

    for current_stage_idx, stage in enumerate(backbone.stages):
        for current_block_idx, block in enumerate(stage.blocks):
            if current_stage_idx == stage_idx and current_block_idx == block_idx:
                return x, hw_shape
            x = block(x, hw_shape)

        if stage.downsample:
            x, hw_shape = stage.downsample(x, hw_shape)

    raise IndexError(
        f'Block index out of range for Swin backbone: stage={stage_idx}, block={block_idx}')


def _batch_size_from_inputs(inputs) -> int:
    if isinstance(inputs, torch.Tensor):
        return int(inputs.shape[0])
    if isinstance(inputs, (list, tuple)):
        return len(inputs)
    raise TypeError(f'Unsupported input batch type: {type(inputs)!r}')


def _get_detection_dataloader(runner, preferred_split: str):
    candidate_splits = [preferred_split]
    for fallback_split in ('train', 'val', 'test'):
        if fallback_split not in candidate_splits:
            candidate_splits.append(fallback_split)

    for split in candidate_splits:
        dataloader = _get_runner_dataloader(runner, split)
        if dataloader is not None:
            return split, dataloader

    raise RuntimeError('No train/val/test dataloader found for GPLQ detection Stage 2.')


def _iter_detection_inputs(runner,
                           model: nn.Module,
                           split: str,
                           max_images: int):
    _, dataloader = _get_detection_dataloader(runner, split)

    yielded = 0
    for data_batch in dataloader:
        processed = model.data_preprocessor(data_batch, training=False)
        inputs = processed['inputs']
        yield inputs
        yielded += _batch_size_from_inputs(inputs)
        if yielded >= max_images:
            break


def _accumulate_regression_stats(
        x: torch.Tensor,
        y: torch.Tensor,
        max_tokens_per_batch: int = 0) -> Tuple[torch.Tensor, torch.Tensor, int]:
    x = x.reshape(-1, x.shape[-1]).float()
    y = y.reshape(-1, y.shape[-1]).float()

    if max_tokens_per_batch and x.shape[0] > max_tokens_per_batch:
        indices = torch.randperm(x.shape[0], device=x.device)[:max_tokens_per_batch]
        x = x.index_select(0, indices)
        y = y.index_select(0, indices)

    x_aug = torch.cat(
        [x, torch.ones((x.shape[0], 1), device=x.device, dtype=x.dtype)], dim=1)
    return x_aug.T @ x_aug, x_aug.T @ y, int(x.shape[0])


def _solve_linear_regression(xtx: torch.Tensor,
                             xty: torch.Tensor,
                             ridge_lambda: float) -> Tuple[torch.Tensor, torch.Tensor]:
    eye = torch.eye(xtx.shape[0], device=xtx.device, dtype=xtx.dtype)
    eye[-1, -1] = 0.0
    xtx = xtx + ridge_lambda * eye

    try:
        coeff = torch.linalg.solve(xtx, xty)
    except torch.linalg.LinAlgError:
        coeff = torch.linalg.pinv(xtx) @ xty

    return coeff[:-1].contiguous(), coeff[-1].contiguous()


def _replace_stage_block(backbone: nn.Module, stage_idx: int, block_idx: int,
                         new_block: nn.Module) -> None:
    backbone.stages[stage_idx].blocks[block_idx] = new_block


class GPLQCompensatedSwinBlock(nn.Module):
    def __init__(self, block: nn.Module, weight: torch.Tensor, bias: torch.Tensor):
        super().__init__()
        self.block = block
        self.compensation_weight = nn.Parameter(weight)
        self.compensation_bias = nn.Parameter(bias)

    def forward(self, x: torch.Tensor, hw_shape):
        out = self.block(x, hw_shape)
        residual = torch.matmul(
            x.to(self.compensation_weight.dtype), self.compensation_weight)
        residual = residual + self.compensation_bias
        return out + residual.to(dtype=out.dtype)


@HOOKS.register_module()
class GPLQActivationQATHook(Hook):
    def __init__(self,
                 quant_cfg: Optional[Dict] = None,
                 calibration_batches: int = 4,
                 skip_modules: Sequence[str] = ('roi_head.mask_head', ),
                 channel_wise: bool = True,
                 dump_scales: bool = True):
        self.quant_cfg = quant_cfg or {}
        self.calibration_batches = calibration_batches
        self.skip_modules = tuple(skip_modules)
        self.channel_wise = channel_wise
        self.dump_scales = dump_scales

    def _prepare_once(self, runner) -> None:
        model = _unwrap_model(runner.model)
        if getattr(model, '_gplq_qat_initialized', False):
            return

        if not getattr(model, '_gplq_qat_applied', False):
            apply_gplq_qat(
                model,
                input_quant_params=self.quant_cfg,
                skip_modules=self.skip_modules,
                channel_wise=self.channel_wise)
            runner.logger.info('Applied GPLQ activation QAT conversion to detector.')

        dataloader = _get_runner_dataloader(runner, 'train')
        if dataloader is None or self.calibration_batches <= 0:
            runner.logger.warning(
                'Skipped GPLQ activation calibration because no train dataloader was found.')
            return

        _reset_activation_collectors(model)
        was_training = model.training
        model.eval()

        device = next(model.parameters()).device
        for batch_idx, data_batch in enumerate(dataloader):
            if batch_idx >= self.calibration_batches:
                break
            processed = model.data_preprocessor(data_batch, training=False)
            with torch.no_grad():
                model(
                    processed['inputs'],
                    processed.get('data_samples'),
                    mode='tensor')

        initialized = _initialize_activation_collectors(model, device)
        runner.logger.info(
            f'Initialized GPLQ activation quantizers from {self.calibration_batches} detection batches. '
            f'Initialized modules: {initialized}.')

        if self.dump_scales and getattr(runner, 'rank', 0) == 0:
            scale_path = Path(runner.work_dir) / 'gplqdet_activation_scales.txt'
            _dump_quant_scales(model, scale_path)
            runner.logger.info(f'Wrote GPLQ activation scales to {scale_path}.')

        if was_training:
            model.train()
        setattr(model, '_gplq_qat_initialized', True)

    def before_train(self, runner) -> None:
        self._prepare_once(runner)

    def before_val(self, runner) -> None:
        self._prepare_once(runner)

    def before_test(self, runner) -> None:
        self._prepare_once(runner)


@HOOKS.register_module()
class GPLQWeightPTQHook(Hook):
    def __init__(self,
                 weight_quant_cfg: Optional[Dict] = None,
                 skip_modules: Sequence[str] = ()):
        self.weight_quant_cfg = weight_quant_cfg or {}
        self.skip_modules = tuple(skip_modules)

    def _apply_once(self, runner) -> None:
        model = _unwrap_model(runner.model)
        if getattr(model, '_gplq_ptq_applied', False):
            set_weight_quant_state(model, True)
            return

        apply_gplq_ptq(
            model,
            weight_quant_params=self.weight_quant_cfg,
            skip_modules=self.skip_modules)
        set_weight_quant_state(model, True)
        runner.logger.info('Applied GPLQ weight PTQ conversion to detector.')

    def before_val(self, runner) -> None:
        self._apply_once(runner)

    def before_test(self, runner) -> None:
        self._apply_once(runner)


@HOOKS.register_module()
class GPLQDetectionStage2Hook(Hook):
    def __init__(self,
                 act_quant_cfg: Optional[Dict] = None,
                 act_skip_modules: Sequence[str] = (),
                 act_channel_wise: bool = True,
                 weight_quant_cfg: Optional[Dict] = None,
                 weight_skip_modules: Sequence[str] = (),
                 compensation_cfg: Optional[Dict] = None):
        self.act_quant_cfg = act_quant_cfg or {}
        self.act_skip_modules = tuple(act_skip_modules)
        self.act_channel_wise = act_channel_wise
        self.weight_quant_cfg = weight_quant_cfg or {}
        self.weight_skip_modules = tuple(weight_skip_modules)

        compensation_cfg = compensation_cfg or {}
        self.apply_compensation = compensation_cfg.get('enabled', True)
        self.compensation_images = int(compensation_cfg.get('images', 512))
        self.max_tokens_per_batch = int(compensation_cfg.get('max_tokens_per_batch', 0))
        self.max_compensation_blocks = int(compensation_cfg.get('max_blocks', 0))
        self.ridge_lambda = float(compensation_cfg.get('ridge_lambda', 1e-4))
        self.reference_backbone = None

    def after_load_checkpoint(self, runner, checkpoint: Dict) -> None:
        model = _unwrap_model(runner.model)
        if getattr(model, '_gplq_stage2_act_restored', False):
            return

        state_dict = _extract_state_dict(checkpoint)

        apply_gplq_qat(
            model,
            input_quant_params=self.act_quant_cfg,
            skip_modules=self.act_skip_modules,
            channel_wise=self.act_channel_wise)

        materialized = _materialize_quant_act_params_from_state_dict(model, state_dict)

        incompatible = model.load_state_dict(
            state_dict, strict=False)
        runner.logger.info(
            'Restored GPLQ detection Stage 1 checkpoint after rebuilding activation quantizers. '
            f'Materialized channel-wise QuantAct params: {materialized}. '
            f'Missing keys: {len(incompatible.missing_keys)}, '
            f'Unexpected keys: {len(incompatible.unexpected_keys)}.')

        self.reference_backbone = copy.deepcopy(model.backbone).cpu()
        setattr(model, '_gplq_stage2_act_restored', True)

    def _apply_block_compensation(self, runner, model: nn.Module) -> None:
        if not self.apply_compensation:
            return
        if not hasattr(model.backbone, 'stages') or not hasattr(model.backbone, 'patch_embed'):
            runner.logger.warning(
                'Skipping GPLQ detection QwT compensation because the backbone is not Swin-like.')
            return

        device = next(model.parameters()).device
        base_backbone = self.reference_backbone
        if base_backbone is None:
            runner.logger.warning(
                'Falling back to a copied PTQ backbone for GPLQ detection compensation '
                'because no pre-PTQ reference backbone was cached.')
            base_backbone = copy.deepcopy(model.backbone)

        base_backbone = copy.deepcopy(base_backbone).to(device)
        base_backbone.eval()
        quant_backbone = model.backbone
        quant_backbone.eval()
        data_split, _ = _get_detection_dataloader(runner, 'train')
        compensated_blocks = 0

        for stage_idx, stage in enumerate(quant_backbone.stages):
            for block_idx in range(len(stage.blocks)):
                if self.max_compensation_blocks and compensated_blocks >= self.max_compensation_blocks:
                    runner.logger.info(
                        'Reached GPLQ detection compensation block limit '
                        f'({self.max_compensation_blocks}); stopping early.')
                    return

                xtx = None
                xty = None
                images_used = 0
                tokens_used = 0
                current_block = quant_backbone.stages[stage_idx].blocks[block_idx]

                if isinstance(current_block, GPLQCompensatedSwinBlock):
                    continue

                runner.logger.info(
                    f'Starting GPLQ detection QwT compensation for Swin stage {stage_idx} '
                    f'block {block_idx} using the {data_split} dataloader.')

                for inputs in _iter_detection_inputs(
                        runner, model, split=data_split, max_images=self.compensation_images):
                    inputs = inputs.to(device, non_blocking=True)
                    with torch.no_grad():
                        base_in, base_hw = _forward_to_swin_block_input(
                            base_backbone, inputs, stage_idx, block_idx)
                        quant_in, quant_hw = _forward_to_swin_block_input(
                            quant_backbone, inputs, stage_idx, block_idx)
                        base_out = base_backbone.stages[stage_idx].blocks[block_idx](
                            base_in, base_hw)
                        quant_out = current_block(quant_in, quant_hw)

                    batch_xtx, batch_xty, batch_tokens = _accumulate_regression_stats(
                        quant_in,
                        base_out - quant_out,
                        max_tokens_per_batch=self.max_tokens_per_batch)
                    xtx = batch_xtx if xtx is None else xtx + batch_xtx
                    xty = batch_xty if xty is None else xty + batch_xty
                    images_used += _batch_size_from_inputs(inputs)
                    tokens_used += batch_tokens
                    if images_used >= self.compensation_images:
                        break

                if xtx is None or xty is None:
                    runner.logger.warning(
                        f'Skipping compensation for Swin stage {stage_idx} block {block_idx} '
                        'because no calibration tokens were collected.')
                    continue

                weight, bias = _solve_linear_regression(
                    xtx, xty, ridge_lambda=self.ridge_lambda)
                compensated_block = GPLQCompensatedSwinBlock(
                    current_block,
                    weight.to(device=device),
                    bias.to(device=device))
                _replace_stage_block(quant_backbone, stage_idx, block_idx, compensated_block)
                runner.logger.info(
                    f'Applied GPLQ detection QwT compensation to Swin stage {stage_idx} '
                    f'block {block_idx} using {images_used} images and {tokens_used} tokens '
                    f'from the {data_split} dataloader.')
                compensated_blocks += 1
                torch.cuda.empty_cache()

    def _prepare_once(self, runner) -> None:
        model = _unwrap_model(runner.model)
        if getattr(model, '_gplq_stage2_prepared', False):
            set_weight_quant_state(model, True)
            return

        if not getattr(model, '_gplq_stage2_act_restored', False):
            runner.logger.warning(
                'GPLQ detection Stage 2 did not observe a quantized Stage 1 checkpoint reload. '
                'Proceeding with the current model state.')

        apply_gplq_ptq(
            model,
            weight_quant_params=self.weight_quant_cfg,
            skip_modules=self.weight_skip_modules)
        set_weight_quant_state(model, True)
        initialized = _initialize_weight_quantizers(model)
        runner.logger.info(
            f'Applied GPLQ detection weight PTQ conversion. '
            f'Initialized quantizers: {initialized}.')

        self._apply_block_compensation(runner, model)
        set_weight_quant_state(model, True)
        setattr(model, '_gplq_stage2_prepared', True)

    def before_val(self, runner) -> None:
        self._prepare_once(runner)

    def before_test(self, runner) -> None:
        self._prepare_once(runner)

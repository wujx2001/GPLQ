# GPLQ

**GPLQ: A General, Practical, and Lightning QAT Method for Vision Transformers** (NeurIPS 2025)

[English](README.md) | [中文](README_zh.md)

Official PyTorch implementation. GPLQ uses a two-stage pipeline: **Stage 1** quantizes activations (W32A4) with a short QAT epoch and TCS-style feature mimicking; **Stage 2** applies weight PTQ plus lightweight compensation (QwT-style).

## Installation

### Option A: Conda (recommended)

```bash
conda create -n GPLQ python=3.10 -y
conda activate GPLQ
cd GPLQ
# Install PyTorch for your CUDA version (see https://pytorch.org/ )
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
pip install -e .
```

You can also use `conda env create -f environment.yml` then `conda activate GPLQ`, and install PyTorch separately as above.

### Option B: venv

```bash
cd GPLQ
python -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118   # pick your CUDA
pip install -r requirements.txt
# Optional: editable install so imports work from any cwd
pip install -e .
```

If you do **not** use `pip install -e .`, set `PYTHONPATH` to the repo root:

```bash
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
```

## Data & checkpoints

- **ImageNet**: standard `train/` and `val/` folder layout.
- **FP32 backbone weights**: use your own Swin / DeiT checkpoints, or download from [timm](https://github.com/huggingface/pytorch-image-models) / official releases. Pass the path to `--finetune` in Stage 1.
- **PCA for TCS**: this repo ships precomputed PCA tensors under `teacher_thing/` for Swin-T/S/B/L (256 components). You can also leave `--pca_params` empty to auto-generate (see `train_stage1.py` help).

## Quick start (shell examples)

| Stage | Script |
|-------|--------|
| Stage 1 — activation QAT | `bash examples/run_stage1_qat.sh` |
| Stage 2 — weight PTQ + compensation (ImageNet val) | `bash examples/run_stage2_ptq.sh` |
| FGVC — linear probe + Stage 2 | `bash examples/run_stage2_fgvc_linear_probe.sh` |
| Detection — Stage 1 QAT | `bash examples/run_detection_stage1.sh` |
| Detection — Stage 2 PTQ / eval | `bash examples/run_detection_stage2.sh /path/to/stage1_checkpoint.pth` |

Set environment variables in the scripts or export them before running, e.g.:

```bash
export IMAGENET_ROOT=/data/imagenet
export FP32_WEIGHTS=/data/weights/swin_tiny_patch4_window7_224.pth
export NUM_GPUS=8
bash examples/run_stage1_qat.sh
```

```bash
export IMAGENET_ROOT=/data/imagenet
export STAGE1_CKPT=/path/to/stage1/.../best_checkpoint.pth
bash examples/run_stage2_ptq.sh
```

`--data-path` should point to the ImageNet root directory that contains both `train/` and `val/`.

## Main entry points

- `tools/train_stage1.py` — Stage 1 training  
- `tools/evaluate_stage2.py` — Stage 2 on ImageNet validation  
- `tools/evaluate_stage2_fgvc_linear_probe.py` — downstream FGVC protocol from the paper  
- `tools/evaluate_stage2_fgvc_linear_probe_deit.py` — DeiT variant  
- `tools/train_detection.py` — detection QAT entry via an external MMDetection 3.x checkout
- `tools/test_detection.py` — detection PTQ / evaluation entry via an external MMDetection 3.x checkout

## Detection

Detection support is included under `gplqdet/`, `configs/detection/`, and the detection launchers in `tools/` / `examples/`.
It does not vendor MMDetection. Instead, point this repo to your MMDetection 3.x checkout:

```bash
export GPLQDET_MMDET_ROOT=/path/to/mmdetection
export GPLQDET_DATA_ROOT=/path/to/coco
```

The detection configs cover the main COCO experiment families used in this project, including:

- Swin-T `1x`
- Swin-T `ms-crop-3x`
- Swin-S `amp-ms-crop-3x`

Representative configs:

- `configs/detection/mask-rcnn_swin-t-p4-w7_fpn_1x_coco_gplq_stage1.py`
- `configs/detection/mask-rcnn_swin-t-p4-w7_fpn_1x_coco_gplq_stage2.py`
- `configs/detection/mask-rcnn_swin-t-p4-w7_fpn_gplq_stage1_ms-crop-3x_coco.py`
- `configs/detection/mask-rcnn_swin-t-p4-w7_fpn_gplq_stage2_ms-crop-3x_coco.py`
- `configs/detection/mask-rcnn_swin-s-p4-w7_fpn_gplq_stage1_amp-ms-crop-3x_coco.py`
- `configs/detection/mask-rcnn_swin-s-p4-w7_fpn_gplq_stage2_amp-ms-crop-3x_coco.py`

Examples:

```bash
bash examples/run_detection_stage1.sh
bash examples/run_detection_stage2.sh /path/to/stage1_checkpoint.pth
```

An additional customizable Stage 1 launcher is provided under `examples/run_detection_stage1_custom.sh`.

## Project layout

```
gplq/           # core: stage1_qat, stage2_ptq, engine
gplqdet/        # detection hooks and quantization wrappers for MMDetection 3.x
models/         # Swin & ViT definitions registered with timm
utils/          # data, distributed helpers
tools/          # training / evaluation scripts
examples/       # minimal runnable shell examples
teacher_thing/  # shipped PCA parameters (small .pth files)
configs/        # detection configs for COCO experiments
```

## License

This repository is distributed under GPL-3.0-only — see [LICENSE](LICENSE).
Third-party notices and retained upstream attributions are listed in [NOTICE](NOTICE).

## Citation

If you use this code, please cite the NeurIPS 2025 paper (bib entry to be added after public release).

```bibtex
@inproceedings{liang2025gplq,
  title     = {GPLQ: A General, Practical, and Lightning QAT Method for Vision Transformers},
  author    = {Liang, Guang and Liu, Xinyao and Wu, Jianxin},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2025}
}
```

*(Update `booktitle`/fields to match the official proceedings entry when available.)*

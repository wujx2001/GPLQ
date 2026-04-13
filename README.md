# GPLQ

**GPLQ: A General, Practical, and Lightning QAT Method for Vision Transformers** (NeurIPS 2025)

[English](README.md) | [中文](README_zh.md)

[Paper (PDF)](https://cs.nju.edu.cn/wujx/paper/GPLQ_NeurIPS2025.pdf) | [Overview (PDF)](assets/overview.pdf)

![GPLQ overview](assets/overview.png)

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
- **PCA for TCS**: this repo ships precomputed PCA tensors under `assets/pca/` for Swin-T/S/B/L (256 components). DeiT defaults to auto-generating PCA if `PCA_PARAMS` / `--pca_params` is left empty.

## Supported backbones

The released scripts expose one shared Stage 1 / Stage 2 interface for Swin and DeiT backbones. Switch backbones by setting `MODEL_NAME`, `TEACHER_MODEL`, `FP32_WEIGHTS`, and optionally `PCA_PARAMS`.

| Family | `MODEL_NAME` | `TEACHER_MODEL` | Shipped PCA |
|--------|---------------|-----------------|-------------|
| Swin-T | `swin_tiny_patch4_window7_224` | same as `MODEL_NAME` | `./assets/pca/swin_tiny_patch4_window7_224/tiny_avg/pca_params_256.pth` |
| Swin-S | `swin_small_patch4_window7_224` | same as `MODEL_NAME` | `./assets/pca/swin_small_patch4_window7_224/small_avg/pca_params_256.pth` |
| Swin-B | `swin_base_patch4_window7_224` | same as `MODEL_NAME` | `./assets/pca/swin_base_patch4_window7_224/base_avg/pca_params_256.pth` |
| Swin-L | `swin_large_patch4_window7_224` | same as `MODEL_NAME` | `./assets/pca/swin_large_patch4_window7_224/large_avg/pca_params_256.pth` |
| DeiT-T | `deit_tiny_patch16_224` | same as `MODEL_NAME` | auto-generate |
| DeiT-S | `deit_small_patch16_224` | same as `MODEL_NAME` | auto-generate |
| DeiT-B | `deit_base_patch16_224` | same as `MODEL_NAME` | auto-generate |

## Quick start (shell examples)

| Stage | Script |
|-------|--------|
| Stage 1 — activation QAT | `bash examples/run_stage1_qat.sh` |
| Stage 2 — weight PTQ + compensation (ImageNet val) | `bash examples/run_stage2_ptq.sh` |
| FGVC — linear probe + Stage 2 | `bash examples/run_stage2_fgvc_linear_probe.sh` |
| FGVC — DeiT wrapper | `bash examples/run_stage2_fgvc_deit.sh` |
| Detection — Stage 1 QAT | `bash examples/run_detection_stage1.sh` |
| Detection — Stage 2 PTQ / eval | `bash examples/run_detection_stage2.sh /path/to/stage1_checkpoint.pth` |

Set environment variables in the scripts or export them before running.

Stage 1 example (`Swin-S`):

```bash
export IMAGENET_ROOT=/data/imagenet
export MODEL_NAME=swin_small_patch4_window7_224
export TEACHER_MODEL=${MODEL_NAME}
export FP32_WEIGHTS=/data/weights/${MODEL_NAME}.pth
export PCA_PARAMS=./assets/pca/swin_small_patch4_window7_224/small_avg/pca_params_256.pth
export NUM_GPUS=8
bash examples/run_stage1_qat.sh
```

Stage 1 example (`DeiT-B`, auto-generated PCA):

```bash
export IMAGENET_ROOT=/data/imagenet
export MODEL_NAME=deit_base_patch16_224
export TEACHER_MODEL=${MODEL_NAME}
export FP32_WEIGHTS=/data/weights/${MODEL_NAME}.pth
unset PCA_PARAMS
bash examples/run_stage1_qat.sh
```

Stage 2 example (`Swin-L` or `DeiT`, same script):

```bash
export IMAGENET_ROOT=/data/imagenet
export MODEL_NAME=swin_large_patch4_window7_224
export STAGE1_CKPT=/path/to/stage1/.../best_checkpoint.pth
bash examples/run_stage2_ptq.sh
```

`--data-path` should point to the ImageNet root directory that contains both `train/` and `val/`.

FGVC example (`DeiT-B`):

```bash
export DATA_PATH=/path/to/FGVC_root
export DATASET_NAME=food101
export MODEL_NAME=deit_base_patch16_224
export STAGE1_CHECKPOINT_PATH=/path/to/stage1/.../best_checkpoint.pth
bash examples/run_stage2_fgvc_deit.sh
```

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
assets/pca/     # shipped PCA parameters (small .pth files)
configs/        # detection configs for COCO experiments
```

## License

This repository is distributed under GPL-3.0-only — see [LICENSE](LICENSE).
Third-party notices and retained upstream attributions are listed in [NOTICE](NOTICE).

## Acknowledgements

This repository builds on ideas and/or code from:

- [RepQ-ViT](https://github.com/zkkli/RepQ-ViT)
- [QwT](https://github.com/wujx2001/QwT)
- [DTL](https://github.com/heekhero/DTL)
- [TCS](https://ojs.aaai.org/index.php/AAAI/article/view/34457)

We thank the original authors for making their work and code publicly available.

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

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

Set environment variables in the scripts or export them before running, e.g.:

```bash
export IMAGENET_TRAIN=/data/imagenet/train
export FP32_WEIGHTS=/data/weights/swin_tiny_patch4_window7_224.pth
export NUM_GPUS=8
bash examples/run_stage1_qat.sh
```

```bash
export IMAGENET_VAL=/data/imagenet/val
export STAGE1_CKPT=/path/to/stage1/.../best_checkpoint.pth
bash examples/run_stage2_ptq.sh
```

## Main entry points

- `tools/train_stage1.py` — Stage 1 training  
- `tools/evaluate_stage2.py` — Stage 2 on ImageNet validation  
- `tools/evaluate_stage2_fgvc_linear_probe.py` — downstream FGVC protocol from the paper  
- `tools/evaluate_stage2_fgvc_linear_probe_deit.py` — DeiT variant  

## Project layout

```
gplq/           # core: stage1_qat, stage2_ptq, engine
models/         # Swin & ViT definitions registered with timm
utils/          # data, distributed helpers
tools/          # training / evaluation scripts
examples/       # minimal runnable shell examples
teacher_thing/  # shipped PCA parameters (small .pth files)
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

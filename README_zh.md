# GPLQ

**GPLQ: A General, Practical, and Lightning QAT Method for Vision Transformers**（NeurIPS 2025）

[English](README.md) | [中文](README_zh.md)

本仓库是论文的官方 PyTorch 实现。GPLQ 采用两阶段流程：

- **Stage 1**：使用短周期 QAT 和 TCS 风格的特征模仿，对激活进行量化，得到 **W32A4** 模型。
- **Stage 2**：在 Stage 1 模型基础上执行权重 PTQ，并加入轻量补偿，得到最终低比特模型。

英文说明见 [README.md](README.md)。

## 安装

### 方式一：Conda（推荐）

```bash
conda create -n GPLQ python=3.10 -y
conda activate GPLQ
cd GPLQ
# 根据你的 CUDA 版本安装 PyTorch，参考 https://pytorch.org/
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
pip install -e .
```

也可以先使用：

```bash
conda env create -f environment.yml
conda activate GPLQ
```

随后按上面的方式单独安装对应 CUDA 版本的 `torch` 与 `torchvision`。

### 方式二：venv

```bash
cd GPLQ
python -m venv .venv
source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
pip install -e .
```

如果不使用 `pip install -e .`，请将仓库根目录加入 `PYTHONPATH`：

```bash
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
```

## 数据与权重

- **ImageNet**：默认使用标准的 `train/` 与 `val/` 目录结构。
- **FP32 预训练权重**：请准备对应的 Swin / DeiT 权重，并在 Stage 1 中通过 `--finetune` 指定路径。
- **TCS 的 PCA 参数**：仓库在 `teacher_thing/` 下提供了 Swin-T/S/B/L 的预计算 PCA 张量（256 components）。如果不指定 `--pca_params`，也可以在运行时自动生成。

## 快速开始

### Stage 1：激活量化 QAT

```bash
bash examples/run_stage1_qat.sh
```

运行前通常需要设置：

```bash
export IMAGENET_TRAIN=/data/imagenet/train
export FP32_WEIGHTS=/data/weights/swin_tiny_patch4_window7_224.pth
export NUM_GPUS=8
```

### Stage 2：ImageNet 验证集上的权重量化与补偿

```bash
bash examples/run_stage2_ptq.sh
```

常见环境变量示例：

```bash
export IMAGENET_VAL=/data/imagenet/val
export STAGE1_CKPT=/path/to/stage1/.../best_checkpoint.pth
```

### FGVC 下游实验

```bash
bash examples/run_stage2_fgvc_linear_probe.sh
```

DeiT 版本可使用：

```bash
bash examples/run_stage2_fgvc_deit.sh
```

## 输出文件

训练和评测脚本会在输出目录中保存常见运行记录，例如：

- `output.txt`
- `hyperparameters.yaml`
- `scales.txt`
- `results_summary.txt`

## 主要入口脚本

- `tools/train_stage1.py`：Stage 1 训练入口
- `tools/evaluate_stage2.py`：Stage 2 ImageNet 评测入口
- `tools/evaluate_stage2_fgvc_linear_probe.py`：论文中的 FGVC 线性探测协议
- `tools/evaluate_stage2_fgvc_linear_probe_deit.py`：DeiT 版本的 FGVC 流程

## 项目结构

```text
gplq/           core implementation: stage1_qat, stage2_ptq, engine
models/         Swin and ViT definitions registered with timm
utils/          data pipeline and distributed utilities
tools/          training and evaluation entry points
examples/       minimal runnable shell examples
teacher_thing/  shipped PCA parameters for TCS
```

## 许可证

本仓库整体采用 `GPL-3.0-only` 许可证，详见 [LICENSE](LICENSE)。
第三方来源说明与保留的上游署名见 [NOTICE](NOTICE)。

## 引用

如果你使用了本仓库，请引用 NeurIPS 2025 论文：

```bibtex
@inproceedings{liang2025gplq,
  title     = {GPLQ: A General, Practical, and Lightning QAT Method for Vision Transformers},
  author    = {Liang, Guang and Liu, Xinyao and Wu, Jianxin},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2025}
}
```

正式 proceedings 信息发布后，可按最终版本更新 `booktitle` 等字段。

# GPLQ

**GPLQ: A General, Practical, and Lightning QAT Method for Vision Transformers**（NeurIPS 2025）

[English](README.md) | [中文](README_zh.md)

[论文 PDF](https://cs.nju.edu.cn/wujx/paper/GPLQ_NeurIPS2025.pdf) | [方法总览 PDF](assets/overview.pdf)

![GPLQ 方法总览](assets/overview.png)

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
- **TCS 的 PCA 参数**：仓库在 `assets/pca/` 下提供了 Swin-T/S/B/L 的预计算 PCA 张量（256 components）。DeiT 默认不附带 PCA 文件，`PCA_PARAMS` 或 `--pca_params` 留空时会在运行时自动生成。

## 支持的骨干网络

当前 release 为 Swin 和 DeiT 骨干提供了一套统一的 Stage 1 / Stage 2 脚本接口。切换到其他骨干时，主要改这几个变量即可：`MODEL_NAME`、`TEACHER_MODEL`、`FP32_WEIGHTS`，以及可选的 `PCA_PARAMS`。

| 系列 | `MODEL_NAME` | `TEACHER_MODEL` | PCA |
|------|---------------|-----------------|-----|
| Swin-T | `swin_tiny_patch4_window7_224` | 与 `MODEL_NAME` 相同 | `./assets/pca/swin_tiny_patch4_window7_224/tiny_avg/pca_params_256.pth` |
| Swin-S | `swin_small_patch4_window7_224` | 与 `MODEL_NAME` 相同 | `./assets/pca/swin_small_patch4_window7_224/small_avg/pca_params_256.pth` |
| Swin-B | `swin_base_patch4_window7_224` | 与 `MODEL_NAME` 相同 | `./assets/pca/swin_base_patch4_window7_224/base_avg/pca_params_256.pth` |
| Swin-L | `swin_large_patch4_window7_224` | 与 `MODEL_NAME` 相同 | `./assets/pca/swin_large_patch4_window7_224/large_avg/pca_params_256.pth` |
| DeiT-T | `deit_tiny_patch16_224` | 与 `MODEL_NAME` 相同 | 自动生成 |
| DeiT-S | `deit_small_patch16_224` | 与 `MODEL_NAME` 相同 | 自动生成 |
| DeiT-B | `deit_base_patch16_224` | 与 `MODEL_NAME` 相同 | 自动生成 |

## 快速开始

### Stage 1：激活量化 QAT

```bash
bash examples/run_stage1_qat.sh
```

运行前通常需要设置：

```bash
export IMAGENET_ROOT=/data/imagenet
export MODEL_NAME=swin_small_patch4_window7_224
export TEACHER_MODEL=${MODEL_NAME}
export FP32_WEIGHTS=/data/weights/${MODEL_NAME}.pth
export PCA_PARAMS=./assets/pca/swin_small_patch4_window7_224/small_avg/pca_params_256.pth
export NUM_GPUS=8
bash examples/run_stage1_qat.sh
```

DeiT 版本示例：

```bash
export IMAGENET_ROOT=/data/imagenet
export MODEL_NAME=deit_base_patch16_224
export TEACHER_MODEL=${MODEL_NAME}
export FP32_WEIGHTS=/data/weights/${MODEL_NAME}.pth
unset PCA_PARAMS
bash examples/run_stage1_qat.sh
```

### Stage 2：ImageNet 验证集上的权重量化与补偿

```bash
bash examples/run_stage2_ptq.sh
```

常见环境变量示例：

```bash
export IMAGENET_ROOT=/data/imagenet
export MODEL_NAME=swin_large_patch4_window7_224
export STAGE1_CKPT=/path/to/stage1/.../best_checkpoint.pth
bash examples/run_stage2_ptq.sh
```

这里的 `--data-path` 应该指向 ImageNet 根目录，也就是同时包含 `train/` 和 `val/` 子目录的路径。

### FGVC 下游实验

```bash
bash examples/run_stage2_fgvc_linear_probe.sh
```

DeiT 版本可使用：

```bash
bash examples/run_stage2_fgvc_deit.sh
```

例如：

```bash
export DATA_PATH=/path/to/FGVC_root
export DATASET_NAME=food101
export MODEL_NAME=deit_base_patch16_224
export STAGE1_CHECKPOINT_PATH=/path/to/stage1/.../best_checkpoint.pth
bash examples/run_stage2_fgvc_deit.sh
```

### Detection

```bash
export GPLQDET_MMDET_ROOT=/path/to/mmdetection
export GPLQDET_DATA_ROOT=/path/to/coco
bash examples/run_detection_stage1.sh
bash examples/run_detection_stage2.sh /path/to/stage1_checkpoint.pth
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
- `tools/train_detection.py`：基于外部 MMDetection 3.x 的 detection QAT 入口
- `tools/test_detection.py`：基于外部 MMDetection 3.x 的 detection PTQ / 测试入口

## Detection

仓库已经包含 detection 相关代码，位于 `gplqdet/`、`configs/detection/`，以及 `tools/` / `examples/` 下的 detection 入口脚本。
这里不会内置 MMDetection，需要你自己准备一个 MMDetection 3.x 仓库，并通过环境变量指定：

```bash
export GPLQDET_MMDET_ROOT=/path/to/mmdetection
export GPLQDET_DATA_ROOT=/path/to/coco
```

`configs/detection/` 中已经补齐了本项目使用的主要 COCO detection 配置族，包括：

- Swin-T `1x`
- Swin-T `ms-crop-3x`
- Swin-S `amp-ms-crop-3x`

代表性配置包括：

- `configs/detection/mask-rcnn_swin-t-p4-w7_fpn_1x_coco_gplq_stage1.py`
- `configs/detection/mask-rcnn_swin-t-p4-w7_fpn_1x_coco_gplq_stage2.py`
- `configs/detection/mask-rcnn_swin-t-p4-w7_fpn_gplq_stage1_ms-crop-3x_coco.py`
- `configs/detection/mask-rcnn_swin-t-p4-w7_fpn_gplq_stage2_ms-crop-3x_coco.py`
- `configs/detection/mask-rcnn_swin-s-p4-w7_fpn_gplq_stage1_amp-ms-crop-3x_coco.py`
- `configs/detection/mask-rcnn_swin-s-p4-w7_fpn_gplq_stage2_amp-ms-crop-3x_coco.py`

运行示例：

```bash
bash examples/run_detection_stage1.sh
bash examples/run_detection_stage2.sh /path/to/stage1_checkpoint.pth
```

另外保留了一个可自定义的 Stage 1 启动脚本：`examples/run_detection_stage1_custom.sh`。

## 项目结构

```text
gplq/           core implementation: stage1_qat, stage2_ptq, engine
gplqdet/        detection hooks and quantization wrappers for MMDetection 3.x
models/         Swin and ViT definitions registered with timm
utils/          data pipeline and distributed utilities
tools/          training and evaluation entry points
examples/       minimal runnable shell examples
assets/pca/     shipped PCA parameters for TCS
configs/        detection configs for COCO experiments
```

## 许可证

本仓库整体采用 `GPL-3.0-only` 许可证，详见 [LICENSE](LICENSE)。
第三方来源说明与保留的上游署名见 [NOTICE](NOTICE)。

## 致谢

本仓库的部分思路和/或代码实现参考了以下开源工作：

- [RepQ-ViT](https://github.com/zkkli/RepQ-ViT)
- [QwT](https://github.com/wujx2001/QwT)
- [DTL](https://github.com/heekhero/DTL)
- [TCS](https://ojs.aaai.org/index.php/AAAI/article/view/34457)

感谢原作者公开他们的论文与代码实现。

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

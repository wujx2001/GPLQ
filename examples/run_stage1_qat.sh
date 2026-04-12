#!/usr/bin/env bash
# GPLQ Stage 1: activation QAT (W32A4) with TCS / PCA feature mimicking.
# Run from repository root:  bash examples/run_stage1_qat.sh
set -euo pipefail

cd "$(dirname "$0")/.."
export PYTHONPATH="${PYTHONPATH:-}:$(pwd)"

# ---- User configuration ----
IMAGENET_ROOT="${IMAGENET_ROOT:-${IMAGENET_TRAIN:-/path/to/imagenet}}"
FP32_WEIGHTS="${FP32_WEIGHTS:-/path/to/swin_tiny_patch4_window7_224.pth}"
NUM_GPUS="${NUM_GPUS:-1}"
MASTER_PORT="${MASTER_PORT:-29532}"

# Pre-computed PCA (shipped under teacher_thing/ for Swin-T/S/B/L)
PCA_PARAMS="${PCA_PARAMS:-./teacher_thing/swin_tiny_patch4_window7_224/tiny_avg/pca_params_256.pth}"
OUT_DIR="${OUT_DIR:-./output/stage1_swin_tiny_w32a4}"

# Create base output directory if it doesn't exist
mkdir -p "${OUT_DIR}"

torchrun --nproc_per_node="${NUM_GPUS}" --master_port="${MASTER_PORT}" tools/train_stage1.py \
  --model swin_tiny_patch4_window7_224 \
  --epochs 1 --warmup-epochs 0 --weight-decay 0. \
  --batch-size 16 \
  --data-path "${IMAGENET_ROOT}" \
  --lr 5e-6 --min-lr 5e-6 --pin-mem \
  --distillation-alpha 0.1 \
  --distillation-type tcs \
  --teacher-model swin_tiny_patch4_window7_224 \
  --output_dir "${OUT_DIR}" \
  --pca_params "${PCA_PARAMS}" \
  --finetune "${FP32_WEIGHTS}" \
  --wbits -1 --abits 4 \
  --clip-grad 1.0 \
  --act-channel-wise \
  --use-amp

CHECKPOINT_DIR=$(ls -td "${OUT_DIR}"/model_* 2>/dev/null | head -1 || true)

if [ -n "${CHECKPOINT_DIR}" ]; then
  echo ""
  echo "Stage 1 training completed!"
  echo "Checkpoint: ${CHECKPOINT_DIR}/best_checkpoint.pth"
  echo "Training log: ${CHECKPOINT_DIR}/output.txt"
else
  echo "Stage 1 done. Checkpoint under: ${OUT_DIR}/"
fi

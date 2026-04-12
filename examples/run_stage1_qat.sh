#!/usr/bin/env bash
# GPLQ Stage 1: activation QAT (W32A4) with TCS / PCA feature mimicking.
# Run from repository root:  bash examples/run_stage1_qat.sh
set -euo pipefail

cd "$(dirname "$0")/.."
export PYTHONPATH="${PYTHONPATH:-}:$(pwd)"

# ---- User configuration ----
MODEL_NAME="${MODEL_NAME:-swin_tiny_patch4_window7_224}"
TEACHER_MODEL="${TEACHER_MODEL:-${MODEL_NAME}}"
IMAGENET_ROOT="${IMAGENET_ROOT:-${IMAGENET_TRAIN:-/path/to/imagenet}}"
FP32_WEIGHTS="${FP32_WEIGHTS:-/path/to/${MODEL_NAME}.pth}"
NUM_GPUS="${NUM_GPUS:-1}"
MASTER_PORT="${MASTER_PORT:-29532}"
BATCH_SIZE="${BATCH_SIZE:-16}"

DEFAULT_PCA_PARAMS=""
case "${MODEL_NAME}" in
  swin_tiny_patch4_window7_224)
    DEFAULT_PCA_PARAMS="./teacher_thing/swin_tiny_patch4_window7_224/tiny_avg/pca_params_256.pth"
    ;;
  swin_small_patch4_window7_224)
    DEFAULT_PCA_PARAMS="./teacher_thing/swin_small_patch4_window7_224/small_avg/pca_params_256.pth"
    ;;
  swin_base_patch4_window7_224)
    DEFAULT_PCA_PARAMS="./teacher_thing/swin_base_patch4_window7_224/base_avg/pca_params_256.pth"
    ;;
  swin_large_patch4_window7_224)
    DEFAULT_PCA_PARAMS="./teacher_thing/swin_large_patch4_window7_224/large_avg/pca_params_256.pth"
    ;;
esac

# Pre-computed PCA is shipped for Swin-T/S/B/L. DeiT defaults to auto-generation.
PCA_PARAMS="${PCA_PARAMS:-${DEFAULT_PCA_PARAMS}}"
OUT_DIR="${OUT_DIR:-./output/stage1_${MODEL_NAME}_w32a4}"

mkdir -p "${OUT_DIR}"

PCA_ARGS=()
if [[ -n "${PCA_PARAMS}" ]]; then
  PCA_ARGS=(--pca_params "${PCA_PARAMS}")
else
  echo "PCA_PARAMS not set; Stage 1 will auto-generate PCA parameters for ${MODEL_NAME}."
fi

torchrun --nproc_per_node="${NUM_GPUS}" --master_port="${MASTER_PORT}" tools/train_stage1.py \
  --model "${MODEL_NAME}" \
  --epochs 1 --warmup-epochs 0 --weight-decay 0. \
  --batch-size "${BATCH_SIZE}" \
  --data-path "${IMAGENET_ROOT}" \
  --lr 5e-6 --min-lr 5e-6 --pin-mem \
  --distillation-alpha 0.1 \
  --distillation-type tcs \
  --teacher-model "${TEACHER_MODEL}" \
  --output_dir "${OUT_DIR}" \
  --finetune "${FP32_WEIGHTS}" \
  --wbits -1 --abits 4 \
  --clip-grad 1.0 \
  --act-channel-wise \
  "${PCA_ARGS[@]}" \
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

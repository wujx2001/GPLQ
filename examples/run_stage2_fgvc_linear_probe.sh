#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
export PYTHONPATH="${PYTHONPATH:-}:$(pwd)"

DATA_PATH="${DATA_PATH:-/path/to/FGVC_root}"
STAGE1_CHECKPOINT_PATH="${STAGE1_CHECKPOINT_PATH:-/path/to/stage1/best_checkpoint.pth}"
DATASET_NAME="${DATASET_NAME:-food101}"
MODEL_NAME="${MODEL_NAME:-swin_tiny_patch4_window7_224}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
EVAL_TOOL="${EVAL_TOOL:-}"

OUT_BASE="${OUT_DIR:-./eval_output_fgvc_${MODEL_NAME}_${DATASET_NAME}}"
TS="$(date +%Y%m%d-%H%M%S)"
RUN_DIR="${OUT_BASE}/run_${TS}"

if [[ ! -d "$DATA_PATH" ]]; then
  echo "ERROR: FGVC root not found: $DATA_PATH"
  exit 1
fi
if [[ ! -f "$STAGE1_CHECKPOINT_PATH" ]]; then
  echo "ERROR: Stage-1 checkpoint not found: $STAGE1_CHECKPOINT_PATH"
  exit 1
fi

mkdir -p "${RUN_DIR}"
echo "Stage2 FGVC run directory: ${RUN_DIR}"

if [[ -z "${EVAL_TOOL}" ]]; then
  if [[ "${MODEL_NAME}" == deit_* ]]; then
    EVAL_TOOL="tools/evaluate_stage2_fgvc_linear_probe_deit.py"
  else
    EVAL_TOOL="tools/evaluate_stage2_fgvc_linear_probe.py"
  fi
fi

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" python "${EVAL_TOOL}" \
  --model "${MODEL_NAME}" \
  --data-path "${DATA_PATH}" \
  --data-set "${DATASET_NAME}" \
  --output_dir "${RUN_DIR}" \
  --flatten-run-dir \
  --device cuda \
  --num_workers 8 \
  --batch-size 64 \
  --use-amp \
  --resume "${STAGE1_CHECKPOINT_PATH}" \
  --abits 4 \
  --act-channel-wise \
  --wbits 4 \
  --apply_weight_quant \
  --apply_compensation \
  --compensation-samples 512 \
  --lp-epochs 100 \
  --lp-batch-size 64 \
  --lp-lr 1e-3 \
  --lp-warmup-epochs 10 \
  --lp-weight-decay 0.0 \
  2>&1 | tee "${RUN_DIR}/output.txt"

echo ""
echo "FGVC Stage2 done: ${DATASET_NAME}"
echo "  Log: ${RUN_DIR}/output.txt"
echo "  Summary: ${RUN_DIR}/results_summary.txt"

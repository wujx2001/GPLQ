#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
export PYTHONPATH="${PYTHONPATH:-}:$(pwd)"

MODEL_NAME="${MODEL_NAME:-swin_tiny_patch4_window7_224}"
IMAGENET_ROOT="${IMAGENET_ROOT:-${IMAGENET_VAL:-/path/to/imagenet}}"
STAGE1_CKPT="${STAGE1_CKPT:-/path/to/stage1/best_checkpoint.pth}"
OUT_BASE="${OUT_DIR:-./eval_output/${MODEL_NAME}_w4a4_qwt}"
COMPENSATION_SAMPLES="${COMPENSATION_SAMPLES:-512}"
BATCH_SIZE="${BATCH_SIZE:-64}"

TS="$(date +%Y%m%d-%H%M%S)"
RUN_DIR="${OUT_BASE}/run_${TS}"
mkdir -p "${RUN_DIR}"

echo "Stage2 run directory: ${RUN_DIR}"
echo "Logging to: ${RUN_DIR}/output.txt"

python tools/evaluate_stage2.py \
  --model "${MODEL_NAME}" \
  --data-path "${IMAGENET_ROOT}" \
  --batch-size "${BATCH_SIZE}" \
  --output_dir "${RUN_DIR}" \
  --flatten-run-dir \
  --resume "${STAGE1_CKPT}" \
  --abits 4 \
  --act-channel-wise \
  --wbits 4 \
  --apply_weight_quant \
  --apply_compensation \
  --compensation-samples "${COMPENSATION_SAMPLES}" \
  --use-amp \
  2>&1 | tee "${RUN_DIR}/output.txt"

echo ""
echo "Stage 2 done."
echo "  Full log:     ${RUN_DIR}/output.txt"
echo "  Hyperparams:  ${RUN_DIR}/hyperparameters.yaml"
echo "  Scales:       ${RUN_DIR}/scales.txt"
echo "  Metrics:      ${RUN_DIR}/results_summary.txt"

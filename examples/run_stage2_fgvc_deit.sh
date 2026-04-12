#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

MODEL_NAME="${MODEL_NAME:-deit_base_patch16_224}"
EVAL_TOOL="${EVAL_TOOL:-tools/evaluate_stage2_fgvc_linear_probe_deit.py}"

export MODEL_NAME
export EVAL_TOOL

exec bash examples/run_stage2_fgvc_linear_probe.sh "$@"

#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG="${CONFIG:-${ROOT_DIR}/configs/detection/mask-rcnn_swin-t-p4-w7_fpn_1x_coco_gplq_stage2.py}"
CHECKPOINT="${1:-}"
WORK_DIR="${WORK_DIR:-${ROOT_DIR}/work_dirs/detection_ptq_swin_t}"
DETECT_PYTHON="${DETECT_PYTHON:-python}"
MMDET_ROOT="${GPLQDET_MMDET_ROOT:-${ROOT_DIR}/third_party/mmdetection}"

if [[ -z "${CHECKPOINT}" ]]; then
  echo "Usage: $0 /path/to/checkpoint.pth" >&2
  exit 1
fi

if [[ ! -d "${MMDET_ROOT}" ]]; then
  echo "Cannot find MMDetection at ${MMDET_ROOT}. Set GPLQDET_MMDET_ROOT to your checkout." >&2
  exit 1
fi

export PYTHONPATH="${ROOT_DIR}:${MMDET_ROOT}:${PYTHONPATH:-}"
export GPLQDET_MMDET_ROOT="${MMDET_ROOT}"
export GPLQDET_PYTHON="${DETECT_PYTHON}"
export GPLQDET_ALLOW_TRAIN_FALLBACK=0

"${DETECT_PYTHON}" "${ROOT_DIR}/tools/test_detection.py" \
  "${CONFIG}" \
  "${CHECKPOINT}" \
  --work-dir "${WORK_DIR}"

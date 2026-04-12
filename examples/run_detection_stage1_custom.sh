#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

CONFIG="${CONFIG:-${ROOT_DIR}/configs/detection/mask-rcnn_swin-t-p4-w7_fpn_1x_coco_gplq_stage1.py}"
WORK_DIR="${WORK_DIR:-${ROOT_DIR}/work_dirs/detection_stage1_custom_run}"
NUM_GPUS="${NUM_GPUS:-8}"
PORT="${PORT:-29535}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-1}"
VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-1}"
NUM_WORKERS="${NUM_WORKERS:-8}"
DETECT_PYTHON="${DETECT_PYTHON:-python}"
MMDET_ROOT="${GPLQDET_MMDET_ROOT:-${ROOT_DIR}/third_party/mmdetection}"

LR="${LR:-5e-6}"
MAX_EPOCHS="${MAX_EPOCHS:-1}"
VAL_INTERVAL="${VAL_INTERVAL:-1}"
WARMUP_ITERS="${WARMUP_ITERS:-100}"
ACCUMULATIVE_COUNTS="${ACCUMULATIVE_COUNTS:-1}"
LOG_INTERVAL="${LOG_INTERVAL:-20}"
LR_SCHEDULER="${LR_SCHEDULER:-constant}"
MIN_LR="${MIN_LR:-1e-6}"
MILESTONES="${MILESTONES:-}"
GAMMA="${GAMMA:-0.1}"

if [[ "${NUM_WORKERS}" -gt 0 ]]; then
  PERSISTENT_WORKERS=True
else
  PERSISTENT_WORKERS=False
fi

if [[ ! -d "${MMDET_ROOT}" ]]; then
  echo "Cannot find MMDetection at ${MMDET_ROOT}. Set GPLQDET_MMDET_ROOT to your checkout." >&2
  exit 1
fi

export PYTHONPATH="${ROOT_DIR}:${MMDET_ROOT}:${PYTHONPATH:-}"
export GPLQDET_MMDET_ROOT="${MMDET_ROOT}"
export GPLQDET_PYTHON="${DETECT_PYTHON}"
export GPLQDET_ALLOW_TRAIN_FALLBACK=0
mkdir -p "${WORK_DIR}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${WORK_DIR}/.triton_autotune}"
mkdir -p "${TRITON_CACHE_DIR}"

case "${LR_SCHEDULER}" in
  constant)
    PARAM_SCHEDULER_PY="
param_scheduler = [
    dict(
        type='LinearLR',
        begin=0,
        end=${WARMUP_ITERS},
        by_epoch=False,
        start_factor=0.1,
    ),
]
"
    ;;
  cosine)
    PARAM_SCHEDULER_PY="
param_scheduler = [
    dict(
        type='LinearLR',
        begin=0,
        end=${WARMUP_ITERS},
        by_epoch=False,
        start_factor=0.1,
    ),
    dict(
        type='CosineAnnealingLR',
        begin=0,
        end=${MAX_EPOCHS},
        T_max=${MAX_EPOCHS},
        by_epoch=True,
        eta_min=${MIN_LR},
    ),
]
"
    ;;
  multistep)
    if [[ -z "${MILESTONES}" ]]; then
      echo "LR_SCHEDULER=multistep requires MILESTONES, e.g. MILESTONES=1 or MILESTONES='1,2'" >&2
      exit 1
    fi
    PARAM_SCHEDULER_PY="
param_scheduler = [
    dict(
        type='LinearLR',
        begin=0,
        end=${WARMUP_ITERS},
        by_epoch=False,
        start_factor=0.1,
    ),
    dict(
        type='MultiStepLR',
        begin=0,
        end=${MAX_EPOCHS},
        by_epoch=True,
        milestones=[${MILESTONES}],
        gamma=${GAMMA},
    ),
]
"
    ;;
  *)
    echo "Unsupported LR_SCHEDULER='${LR_SCHEDULER}'. Use constant, cosine, or multistep." >&2
    exit 1
    ;;
esac

GENERATED_CONFIG="${WORK_DIR}/autogen_train_config.py"
cat > "${GENERATED_CONFIG}" <<CFGEOF
_base_ = ['${CONFIG}']

train_cfg = dict(
    max_epochs=${MAX_EPOCHS},
    val_interval=${VAL_INTERVAL},
)

optim_wrapper = dict(
    optimizer=dict(lr=${LR}),
    accumulative_counts=${ACCUMULATIVE_COUNTS},
)

default_hooks = dict(
    logger=dict(interval=${LOG_INTERVAL}),
)

train_dataloader = dict(
    batch_size=${TRAIN_BATCH_SIZE},
    num_workers=${NUM_WORKERS},
    persistent_workers=${PERSISTENT_WORKERS},
)

val_dataloader = dict(
    batch_size=${VAL_BATCH_SIZE},
    num_workers=${NUM_WORKERS},
    persistent_workers=${PERSISTENT_WORKERS},
)

test_dataloader = dict(
    batch_size=${VAL_BATCH_SIZE},
    num_workers=${NUM_WORKERS},
    persistent_workers=${PERSISTENT_WORKERS},
)
${PARAM_SCHEDULER_PY}
CFGEOF

echo "Using generated config: ${GENERATED_CONFIG}"
echo "Using MMDetection root: ${MMDET_ROOT}"

"${DETECT_PYTHON}" -m torch.distributed.run \
  --nproc_per_node="${NUM_GPUS}" \
  --master_port="${PORT}" \
  "${ROOT_DIR}/tools/train_detection.py" \
  "${GENERATED_CONFIG}" \
  --launcher pytorch \
  --work-dir "${WORK_DIR}"

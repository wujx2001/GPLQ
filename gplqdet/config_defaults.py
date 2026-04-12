from __future__ import annotations

import os
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def _existing_path(candidates: list[Path]) -> Path | None:
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def default_mmdet_root() -> Path:
    env_value = os.environ.get('GPLQDET_MMDET_ROOT')
    if env_value:
        return Path(env_value).expanduser().resolve()

    candidates = [
        REPO_ROOT / 'third_party' / 'mmdetection',
        REPO_ROOT.parent / 'mmdetection',
    ]
    match = _existing_path(candidates)
    return match if match is not None else candidates[0]


def mmdet_config(config_name: str) -> str:
    return str(default_mmdet_root() / 'configs' / 'swin' / config_name)


def default_coco_root() -> str:
    env_value = os.environ.get('GPLQDET_DATA_ROOT')
    if env_value:
        root = Path(env_value).expanduser()
    else:
        candidates = [
            REPO_ROOT / 'data' / 'coco',
            REPO_ROOT.parent / 'data' / 'coco',
        ]
        root = _existing_path(candidates) or Path('data/coco')
    root_str = str(root)
    return root_str if root_str.endswith('/') else root_str + '/'


def official_detection_checkpoint(filename: str) -> str:
    return (
        'https://download.openmmlab.com/mmdetection/v2.0/swin/'
        f'{filename}'
    )


def detection_load_from(env_key: str, filename: str) -> str:
    return os.environ.get(env_key, official_detection_checkpoint(filename))

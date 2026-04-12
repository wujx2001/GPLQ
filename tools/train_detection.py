#!/usr/bin/env python3
import importlib.util
import os
import runpy
import subprocess
import sys
from pathlib import Path


def _default_mmdet_root(repo_root: Path) -> Path:
    candidates = [
        repo_root / 'third_party' / 'mmdetection',
        repo_root.parent / 'mmdetection',
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def _runtime_python():
    candidate = os.environ.get('GPLQDET_PYTHON')
    if candidate and os.path.exists(candidate):
        return candidate
    venv_python = Path('.venv/bin/python')
    if venv_python.exists():
        return str(venv_python.resolve())
    current_python = sys.executable
    if current_python and os.path.exists(current_python):
        return current_python
    return None


def _ensure_runtime_deps():
    if os.environ.get('GPLQDET_SKIP_REEXEC') == '1':
        return

    missing = [pkg for pkg in ('mmengine', 'mmdet') if importlib.util.find_spec(pkg) is None]
    if not missing:
        return

    env = os.environ.copy()
    env['GPLQDET_SKIP_REEXEC'] = '1'
    runtime_python = _runtime_python()
    if runtime_python is not None:
        subprocess.run([runtime_python, __file__, *sys.argv[1:]], check=True, env=env)
        raise SystemExit(0)
    subprocess.run(['conda', 'run', '-n', 'detect', 'python', __file__, *sys.argv[1:]], check=True, env=env)
    raise SystemExit(0)


def main():
    _ensure_runtime_deps()
    repo_root = Path(__file__).resolve().parents[1]
    default_mmdet_root = _default_mmdet_root(repo_root)
    mmdet_root = Path(os.environ.get('GPLQDET_MMDET_ROOT', str(default_mmdet_root)))
    if not mmdet_root.exists():
        raise FileNotFoundError(
            f'Cannot find MMDetection root at {mmdet_root}. '
            'Set GPLQDET_MMDET_ROOT to your MMDetection checkout path.')

    sys.path.insert(0, str(mmdet_root))
    sys.path.insert(0, str(repo_root))
    runpy.run_path(str(mmdet_root / 'tools' / 'train.py'), run_name='__main__')


if __name__ == '__main__':
    main()

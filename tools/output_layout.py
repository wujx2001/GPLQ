# Shared helpers for experiment output directories (Stage 1 / Stage 2).
import datetime
import os
from pathlib import Path

import yaml


def prepare_stage2_output_dir(args, tag_prefix: str = "stage2") -> None:
    """
    Mirror train_stage1 layout: create a timestamped subdirectory under args.output_dir,
    save hyperparameters.yaml, and set args.output_dir to the new path.

    If args.flatten_run_dir is True, treat args.output_dir as the final directory
    (launcher already created a unique path) and only write hyperparameters.yaml there.

    Args:
        args: argparse Namespace with .output_dir, .model, .wbits, .abits, and optionally:
              .data_set (FGVC), .flatten_run_dir
        tag_prefix: 'stage2' or 'stage2_fgvc' etc.
    """
    if not getattr(args, "output_dir", None):
        return

    if getattr(args, "flatten_run_dir", False):
        run_dir = Path(args.output_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        with open(run_dir / "hyperparameters.yaml", "w", encoding="utf-8") as f:
            yaml.dump(vars(args), f, default_flow_style=False)
        return

    ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    extra = ""
    ds = getattr(args, "data_set", None)
    if ds and str(ds).upper() not in ("IMNET", "CIFAR", "INAT", "INAT19"):
        extra = f"_{ds}"

    sub_name = (
        f"{tag_prefix}_{args.model}_w{args.wbits}a{args.abits}{extra}_{ts}"
    )
    base = args.output_dir
    run_dir = Path(base) / sub_name
    run_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir = str(run_dir)
    with open(run_dir / "hyperparameters.yaml", "w", encoding="utf-8") as f:
        yaml.dump(vars(args), f, default_flow_style=False)

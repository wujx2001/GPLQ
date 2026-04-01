"""Compatibility helper for PyTorch 2.6+, where torch.load defaults to weights_only=True.
Training checkpoints that include argparse.Namespace or similar objects require
weights_only=False and should only be loaded from trusted local files.
"""
import torch

def torch_load_checkpoint(path, map_location="cpu"):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)

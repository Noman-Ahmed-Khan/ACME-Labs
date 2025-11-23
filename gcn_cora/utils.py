# gcn_cora/utils.py
"""
Utility functions: seed setting, accuracy, saving/loading model helpers.
"""

import random
import numpy as np
import torch
import shutil
import os


def set_seed(seed: int = 42, cuda: bool = True):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if cuda and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # For some bitwise reproducibility (not guaranteed across hardware)
    torch.use_deterministic_algorithms(False)  # keep False for performance; set True if needed


def accuracy(output, labels, mask):
    """
    Compute accuracy given log-probabilities (output), true labels and boolean mask.
    """
    preds = output.argmax(dim=1)
    correct = (preds[mask] == labels[mask]).sum().item()
    total = int(mask.sum().item())
    if total == 0:
        return 0.0
    return correct / total


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def clean_outputs(clean_images: bool = False):
    """
    Clean all generated outputs (checkpoints, optionally images).

    Args:
        clean_images (bool): 
            If True, removes all images from outputs/figures/.
            If False, keeps images and only removes checkpoints.
    """

    # Clean checkpoints
    ckpt_dir = "outputs/checkpoints"
    if os.path.exists(ckpt_dir):
        shutil.rmtree(ckpt_dir)
        print(f"[CLEAN] Removed: {ckpt_dir}")
    else:
        print(f"[CLEAN] No checkpoints found.")

    # Clean figures (if allowed)
    fig_dir = "outputs/figures"
    if clean_images:
        if os.path.exists(fig_dir):
            shutil.rmtree(fig_dir)
            print(f"[CLEAN] Removed: {fig_dir}")
        else:
            print(f"[CLEAN] No figures found.")
    else:
        print("[CLEAN] Images preserved (use --clean_images to remove them).")

    # Recreate directories for next runs
    ensure_dir(ckpt_dir)
    ensure_dir(fig_dir)
    print("[CLEAN] Cleanup complete.")

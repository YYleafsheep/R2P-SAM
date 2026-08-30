"""Mask I/O utilities."""
import os
import numpy as np


def save_masks(masks_data, save_path):
    """
    Save instance masks to a compressed .npz file.

    Args:
        masks_data: List of dicts, each with keys 'mask', 'score', 'hair_id'.
        save_path: Destination file path (extension .npz will be added if absent).
    """
    save_dir = os.path.dirname(save_path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    binary_masks = []
    scores = []
    hair_ids = []
    for mask_data in masks_data:
        binary_masks.append(mask_data['mask'])
        scores.append(mask_data['score'])
        hair_ids.append(mask_data['hair_id'])

    if binary_masks:
        np.savez_compressed(
            save_path,
            masks=np.stack(binary_masks),
            scores=np.array(scores, dtype=np.float32),
            hair_ids=np.array(hair_ids),
        )
    else:
        print("Warning: No masks to save")
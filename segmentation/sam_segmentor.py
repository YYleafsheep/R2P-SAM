"""SAM-based instance segmentation wrapper."""
import torch
import numpy as np
from segment_anything import sam_model_registry, SamPredictor


class SamHairSegmentor:
    """Thin wrapper around SAM's SamPredictor for point- and box-prompted segmentation."""

    def __init__(self, checkpoint_path, model_type="vit_h", device="cuda"):
        """
        Args:
            checkpoint_path: Path to the SAM checkpoint file.
            model_type: One of "vit_h", "vit_l", "vit_b".
            device: Torch device string.
        """
        self.device = device if torch.cuda.is_available() else "cpu"
        sam = sam_model_registry[model_type](checkpoint=checkpoint_path)
        sam.to(device=self.device)
        self.predictor = SamPredictor(sam)

    def set_image(self, image):
        """
        Encode an image for subsequent predict() calls.

        Args:
            image: RGB image as a uint8 numpy array (H, W, 3).
        """
        self.predictor.set_image(image)

    def predict(self, point_coords=None, point_labels=None, box=None, multimask_output=True):
        """
        Run SAM inference given point and/or box prompts.

        Args:
            point_coords: (N, 2) float32 array of (x, y) prompt coordinates.
            point_labels: (N,) int array — 1 for foreground, 0 for background.
            box: [x1, y1, x2, y2] bounding-box prompt (optional).
            multimask_output: If True, return three candidate masks.

        Returns:
            masks:  (K, H, W) bool array.
            scores: (K,) float confidence scores.
            logits: (K, 256, 256) raw logits.
        """
        if point_coords is not None:
            point_coords = np.array(point_coords, dtype=np.float32)
        if point_labels is not None:
            point_labels = np.array(point_labels, dtype=np.float32)
        if box is not None:
            box = np.array(box, dtype=np.float32)[None, :]

        masks, scores, logits = self.predictor.predict(
            point_coords=point_coords,
            point_labels=point_labels,
            box=box,
            multimask_output=multimask_output
        )
        return masks, scores, logits
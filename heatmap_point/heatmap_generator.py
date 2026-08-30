"""
Heatmap-based seed point extraction pipeline.

Loads a heatmap model, runs inference on an input image, and extracts
per-strand seed point coordinates via adaptive peak detection.
"""

import numpy as np
import cv2
import torch
import torch.nn as nn
from typing import Dict, List, Tuple, Optional
from torchvision import transforms
from skimage.feature import peak_local_max
from skimage.draw import line as sk_line
from sklearn.neighbors import KDTree
from models.model import (
    ResNet50HairNet,
    ResNet101HairNet,
)


# ==================== Default config ====================

DEFAULT_POINT_CFG = {
    # adaptive thresholds
    "base_peak_thr": 0.3,
    "base_nms_thr":  0.4,
    "min_peak_thr":  0.2,
    "min_nms_thr":   0.23,

    # spatial distance thresholds
    "stage1_min_distance": 10,
    "stage3_min_distance": 15,
    "recall_min_dist": 15,
    "recall_rgb_thr": 120,
    "recall_max": 60,

    # recall enhancement
    "recall_min_peak_floor": 0.2,
    "recall_min_peak_delta": 0.05,
}


# ==================== Model loading ====================

def load_heatmap_model(
    checkpoint_path: str,
    arch: str = "resnet50",
    use_hair_modules: bool = True,
    hair_block_type: str = "lite",
    device: str = "cuda:0"
) -> Tuple[nn.Module, List[float], List[float]]:
    """
    Load a heatmap model from a checkpoint.

    Args:
        checkpoint_path: Path to the .pth checkpoint file.
        arch: Architecture name — "resnet50" or "resnet101".
        use_hair_modules: Whether to use hair-specific attention blocks.
        hair_block_type: Hair block variant (currently "lite").
        device: Torch device string.

    Returns:
        model: Loaded model in eval mode.
        mean: Normalisation mean [R, G, B].
        std:  Normalisation std  [R, G, B].
    """
    ckpt = torch.load(checkpoint_path, map_location="cpu")

    if "normalization" in ckpt:
        mean = ckpt["normalization"]["mean"]
        std = ckpt["normalization"]["std"]
    else:
        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]
        print("Warning: normalisation params not found in checkpoint, using ImageNet defaults.")

    if arch == "resnet50":
        model = ResNet50HairNet(in_channels=3, out_channels=1,
                                use_hair_modules=use_hair_modules,
                                hair_block_type=hair_block_type,
                                pretrained=False)
    elif arch == "resnet101":
        model = ResNet101HairNet(in_channels=3, out_channels=1,
                                 use_hair_modules=use_hair_modules,
                                 hair_block_type=hair_block_type,
                                 pretrained=False)
    else:
        raise ValueError(f"Unknown arch type: {arch}. Choose from: resnet50, resnet101")

    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(device)
    model.eval()
    print(f"Loaded model: {arch} from {checkpoint_path}")
    print(f"  Normalisation — mean={mean}, std={std}")
    return model, mean, std


# ==================== Preprocessing ====================

def preprocess_image(
    image_bgr: np.ndarray,
    target_size: Tuple[int, int] = (768, 1024),
    mean: List[float] = [0.485, 0.456, 0.406],
    std: List[float] = [0.229, 0.224, 0.225],
    device: str = "cuda:0"
) -> Tuple[torch.Tensor, np.ndarray]:
    """
    Preprocess a BGR image for heatmap model inference.

    Args:
        image_bgr: Input image in BGR format (OpenCV).
        target_size: (H, W) to resize to.
        mean/std: Normalisation parameters.
        device: Torch device string.

    Returns:
        img_tensor: [1, 3, H, W] normalised tensor on device.
        img_resized_rgb: [H, W, 3] uint8 RGB (for post-processing).
    """
    img_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (target_size[1], target_size[0]))  # (W, H)
    transform = transforms.Compose([
        transforms.ToTensor(),  # [0,255] -> [0,1]
        transforms.Normalize(mean=mean, std=std)
    ])
    img_tensor = transform(img_resized).unsqueeze(0).to(device)  # [1,3,H,W]
    return img_tensor, img_resized


# ==================== Heatmap post-processing ====================

def compute_adaptive_thresholds(pred_np, cfg: Dict[str, float]):
    max_v = float(pred_np.max())

    base_peak = cfg["base_peak_thr"]
    base_nms = cfg["base_nms_thr"]
    min_peak_thr = cfg["min_peak_thr"]
    min_nms_thr = cfg["min_nms_thr"]

    peak_from_max = 0.6 * max_v
    nms_from_max = 0.6 * max_v

    if max_v > 0.8:
        peak_thr = max(min_peak_thr, min(base_peak, peak_from_max))
        nms_thr = max(min_nms_thr, min(base_nms, nms_from_max))
    else:
        peak_thr = max(min_peak_thr, peak_from_max)
        nms_thr = max(min_nms_thr, nms_from_max)

    return peak_thr, nms_thr


def recall_enhancement_with_kdtree(
    pred_np: np.ndarray,
    img_for_check: np.ndarray,
    coordinates: np.ndarray,
    cfg: Dict,
) -> np.ndarray:
    """Add missed seed points that lie near existing ones along bright image edges."""
    min_dist = cfg["recall_min_dist"]
    rgb_thr = cfg["recall_rgb_thr"]
    max_recall = cfg["recall_max"]

    if len(coordinates) == 0:
        return np.empty((0, 2), dtype=float)

    H, W = pred_np.shape
    existing_set = set(map(lambda p: (int(p[0]), int(p[1])), coordinates))
    added_points = []

    coords_array = np.array(coordinates)
    tree = KDTree(coords_array)

    peak_thr_img, _ = compute_adaptive_thresholds(pred_np, cfg)
    recall_peak_thr = max(cfg["recall_min_peak_floor"],
                          peak_thr_img - cfg["recall_min_peak_delta"])

    candid_yx = np.argwhere(pred_np > recall_peak_thr)
    if len(candid_yx) == 0:
        return coordinates

    candid_responses = pred_np[candid_yx[:, 0], candid_yx[:, 1]]
    sorted_indices = np.argsort(candid_responses)[::-1]
    candid_yx = candid_yx[sorted_indices]
    candid_yx = candid_yx[:min(len(candid_yx), max_recall * 3)]

    for y, x in candid_yx:
        y = int(y); x = int(x)
        if (y, x) in existing_set:
            continue
        if len(added_points) >= max_recall:
            break
        neighbor_inds = tree.query_radius([[y, x]], r=min_dist)[0]
        if len(neighbor_inds) == 0 or len(neighbor_inds) > 5:
            continue
        for idx in neighbor_inds:
            cy, cx = coords_array[idx]
            rr, cc = sk_line(int(y), int(x), int(cy), int(cx))
            rr = np.clip(rr, 0, H - 1)
            cc = np.clip(cc, 0, W - 1)
            gray_line = (0.299 * img_for_check[rr, cc, 0] +
                         0.587 * img_for_check[rr, cc, 1] +
                         0.114 * img_for_check[rr, cc, 2])
            if np.max(gray_line) > rgb_thr:
                added_points.append([float(y), float(x)])
                existing_set.add((y, x))
                break

    if added_points:
        return np.concatenate([coordinates, np.array(added_points)])
    return coordinates


def extract_points_from_heatmap_np(
    pred_np: np.ndarray,
    img_resized_np: np.ndarray,
    cfg: Dict = None
) -> np.ndarray:
    """
    Extract seed point coordinates from a heatmap.

    Args:
        pred_np: [H, W] heatmap in [0, 1].
        img_resized_np: [H, W, 3] RGB uint8 (used for recall enhancement).
        cfg: Point extraction config dict (defaults to DEFAULT_POINT_CFG).

    Returns:
        coords: [[y, x], ...] at heatmap resolution.
    """
    if cfg is None:
        cfg = DEFAULT_POINT_CFG

    H, W = pred_np.shape
    peak_thr_img, nms_thr_img = compute_adaptive_thresholds(pred_np, cfg)

    coords_stage1 = peak_local_max(
        pred_np,
        min_distance=cfg["stage1_min_distance"],
        threshold_abs=peak_thr_img
    )

    # second-pass NMS
    mask_tmp = np.zeros_like(pred_np, dtype=np.float32)
    for y, x in coords_stage1:
        yy = int(round(y)); xx = int(round(x))
        if 0 <= yy < H and 0 <= xx < W:
            mask_tmp[yy, xx] = pred_np[yy, xx]

    coords_stage3 = peak_local_max(
        mask_tmp,
        min_distance=cfg["stage3_min_distance"],
        threshold_abs=nms_thr_img
    )

    return coords_stage3  # [[y,x], ...]


# ==================== Public API ====================

@torch.no_grad()
def predict_heatmap_and_extract_points(
    model: nn.Module,
    image_bgr: np.ndarray,
    target_size: Tuple[int, int] = (960, 1280),
    mean: List[float] = [0.485, 0.456, 0.406],
    std: List[float] = [0.229, 0.224, 0.225],
    point_cfg: Dict = None,
    device: str = "cuda:0",
    return_heatmap: bool = False
) -> Dict:
    """
    Full pipeline: BGR image -> heatmap -> seed points.

    Args:
        model: Loaded heatmap model.
        image_bgr: Input image in BGR format.
        target_size: (H, W) inference resolution.
        mean/std: Normalisation parameters.
        point_cfg: Point extraction config (defaults to DEFAULT_POINT_CFG).
        device: Torch device string.
        return_heatmap: If True, include the raw heatmap in the result dict.

    Returns:
        dict with keys:
          "points"     — [[y, x], ...] at target_size resolution
          "num_points" — number of detected seeds
          "heatmap"    — [H, W] float32 (only if return_heatmap=True)
    """
    if point_cfg is None:
        point_cfg = DEFAULT_POINT_CFG

    img_tensor, img_resized_rgb = preprocess_image(image_bgr, target_size, mean, std, device)
    pred_heatmap = model(img_tensor)              # [1,1,H,W]
    pred_np = pred_heatmap[0, 0].detach().cpu().numpy()  # [H,W]

    coords = extract_points_from_heatmap_np(pred_np, img_resized_rgb, point_cfg)

    result = {"points": coords, "num_points": len(coords)}
    if return_heatmap:
        result["heatmap"] = pred_np
    return result


def rescale_points_to_original(points_heatmap, original_size, heatmap_size):
    """
    Scale seed point coordinates from heatmap resolution back to original image resolution.

    Args:
        points_heatmap: [[y, x], ...] at heatmap resolution.
        original_size:  (H_orig, W_orig).
        heatmap_size:   (H_heat, W_heat).

    Returns:
        points_orig: [[y, x], ...] at original resolution (float32 numpy array).
    """
    if len(points_heatmap) == 0:
        return np.array([])

    points_orig = np.array(points_heatmap, dtype=np.float32)
    H_orig, W_orig = original_size
    H_heat, W_heat = heatmap_size
    points_orig[:, 0] *= H_orig / H_heat  # y
    points_orig[:, 1] *= W_orig / W_heat  # x
    return points_orig


# ==================== Visualisation ====================

def visualize_heatmap(
    heatmap: np.ndarray,
    image_bgr: np.ndarray = None,
    alpha: float = 0.5,
    colormap: int = cv2.COLORMAP_JET,
    normalize: bool = True
) -> np.ndarray:
    """
    Render a heatmap as a colour image, optionally overlaid on the source image.

    Args:
        heatmap: [H, W] array (any range).
        image_bgr: BGR image to overlay on (optional).
        alpha: Heatmap opacity when overlaid.
        colormap: OpenCV colourmap constant.
        normalize: Normalise heatmap to [0, 1] before rendering.

    Returns:
        vis: [H, W, 3] BGR image.
    """
    if normalize:
        hmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
    else:
        hmap = np.clip(heatmap, 0, 1)

    hmap_color = cv2.applyColorMap((hmap * 255).astype(np.uint8), colormap)

    if image_bgr is not None:
        if image_bgr.shape[:2] != hmap_color.shape[:2]:
            hmap_color = cv2.resize(hmap_color, (image_bgr.shape[1], image_bgr.shape[0]))
        return cv2.addWeighted(image_bgr, 1 - alpha, hmap_color, alpha, 0)
    return hmap_color


def visualize_points_and_heatmap(
    image_bgr: np.ndarray,
    points: np.ndarray,
    heatmap: np.ndarray = None,
    heatmap_alpha: float = 0.4,
    point_color: Tuple[int, int, int] = (0, 255, 0),
    point_radius: int = 3,
    show_index: bool = False
) -> np.ndarray:
    """
    Draw seed points on an image, optionally with a heatmap overlay.

    Args:
        image_bgr: [H, W, 3] BGR image.
        points: [[y, x], ...] point coordinates.
        heatmap: [H, W] heatmap (optional).
        heatmap_alpha: Heatmap opacity.
        point_color: Point colour in (B, G, R).
        point_radius: Point circle radius in pixels.
        show_index: Annotate each point with its index.

    Returns:
        vis: [H, W, 3] BGR image.
    """
    vis = visualize_heatmap(heatmap, image_bgr, alpha=heatmap_alpha) if heatmap is not None else image_bgr.copy()

    for idx, (y, x) in enumerate(points):
        cv2.circle(vis, (int(x), int(y)), point_radius, point_color, -1)
        if show_index:
            cv2.putText(vis, str(idx), (int(x) + 5, int(y) - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    return vis

def save_visualization(
    vis: np.ndarray,
    save_path: str,
    add_info: Dict = None
) -> None:
    """
    Save a visualisation image, optionally with an info bar at the top.

    Args:
        vis: [H, W, 3] BGR image.
        save_path: Output file path.
        add_info: Optional dict of key-value pairs to render as a text bar.
    """
    if add_info:
        info_text = " | ".join([f"{k}: {v}" for k, v in add_info.items()])
        h, w = vis.shape[:2]
        vis_with_info = np.zeros((h + 30, w, 3), dtype=np.uint8)
        vis_with_info[30:, :] = vis
        cv2.putText(vis_with_info, info_text, (10, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.imwrite(save_path, vis_with_info)
    else:
        cv2.imwrite(save_path, vis)
    print(f"Saved visualisation: {save_path}")


# ==================== CLI entry point ====================

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--arch", default="resnet50")
    ap.add_argument("--image", required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    model, mean, std = load_heatmap_model(a.checkpoint, arch=a.arch, device=a.device)
    image_bgr = cv2.imread(a.image)
    result = predict_heatmap_and_extract_points(
        model=model, image_bgr=image_bgr,
        target_size=(960, 1280), mean=mean, std=std,
        point_cfg=DEFAULT_POINT_CFG, device=a.device, return_heatmap=True
    )
    print(f"Detected {result['num_points']} seed points.")
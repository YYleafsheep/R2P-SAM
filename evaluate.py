import os
import json
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm
import argparse
from collections import defaultdict

from utils.visualization import generate_distinct_colors
from hair_tracking.hair import generate_prompts
from utils.io_utils import save_masks
from segmentation.sam_segmentor import SamHairSegmentor
from heatmap_point.heatmap_generator import (
    load_heatmap_model,
    predict_heatmap_and_extract_points,
    rescale_points_to_original,
    DEFAULT_POINT_CFG
)


# ============================================================
# Evaluation helpers
# ============================================================
def load_ground_truth_masks(label_dir):
    """Load per-instance GT masks from a directory of PNG files."""
    label_dir = Path(label_dir)
    if not label_dir.exists():
        return []
    
    mask_files = sorted(label_dir.glob('*.png'))
    if len(mask_files) == 0:
        return []
    
    gt_masks = []
    for mask_file in mask_files:
        mask = cv2.imread(str(mask_file), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            continue
        mask = (mask > 127).astype(np.uint8)
        gt_masks.append(mask)
    
    return gt_masks


def load_predicted_masks(mask_path):
    """Load predicted masks from a .npz file saved by save_masks()."""
    if not os.path.exists(mask_path):
        return []
    
    data = np.load(mask_path, allow_pickle=True)

    if 'masks' in data:
        masks_arr = data['masks']
    elif 'arr_0' in data:
        masks_arr = data['arr_0']
    else:
        return []

    scores_arr = data['scores'] if 'scores' in data else np.ones(len(masks_arr), dtype=np.float32)

    pred_masks = []
    for i, mask in enumerate(masks_arr):
        mask = mask.astype(np.uint8) if mask.dtype == bool else mask
        pred_masks.append({'mask': mask, 'score': float(scores_arr[i])})

    return pred_masks


def calculate_iou(pred_mask, gt_mask):
    intersection = np.logical_and(pred_mask, gt_mask).sum()
    union = np.logical_or(pred_mask, gt_mask).sum()
    iou = intersection / union if union != 0 else 0
    return iou

def compute_iou_matrix(pred_bool_list, gt_bool_list):
    """Precompute pairwise IoU matrix between all predictions and GTs."""
    P, G = len(pred_bool_list), len(gt_bool_list)
    if P == 0 or G == 0:
        return np.zeros((P, G), dtype=np.float32)

    iou = np.zeros((P, G), dtype=np.float32)
    for i, p in enumerate(pred_bool_list):
        p_sum = int(p.sum())
        for j, g in enumerate(gt_bool_list):
            inter = int(np.logical_and(p, g).sum())
            union = p_sum + int(g.sum()) - inter
            iou[i, j] = (inter / union) if union > 0 else 0.0
    return iou

def _to_bool_mask(m):
    # m: uint8/bool/0-255
    if m.dtype == bool:
        return m
    return (m > 0)

def calculate_dice(pred_mask, gt_mask, eps=1e-8):
    p = _to_bool_mask(pred_mask)
    g = _to_bool_mask(gt_mask)
    ps = int(p.sum()); gs = int(g.sum())
    if ps == 0 and gs == 0:
        return 1.0
    if ps == 0 or gs == 0:
        return 0.0
    inter = int(np.logical_and(p, g).sum())
    return float((2.0 * inter) / (ps + gs + eps))

def _surface(mask_bool, kernel_size=3):
    # surface = mask XOR erode(mask)
    m = mask_bool.astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    er = cv2.erode(m, k, iterations=1)
    return (m ^ er).astype(bool)

def _distance_to_surface(surface_bool):
    dt_in = np.where(surface_bool, 0, 1).astype(np.uint8)
    try:
        return cv2.distanceTransform(dt_in, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    except Exception:
        return cv2.distanceTransform(dt_in, cv2.DIST_L2, 5)
    
def _precompute_surface_dt(mask_list_bool, kernel_size=3):
    surfs, dts, ns = [], [], []
    for mb in mask_list_bool:
        s = _surface(mb, kernel_size=kernel_size)
        surfs.append(s)
        ns.append(int(s.sum()))
        dts.append(_distance_to_surface(s))
    return surfs, dts, ns

def calculate_nsd_from_precomp(pred_surf, pred_dt, pred_surf_n,
                               gt_surf, gt_dt, gt_surf_n,
                               tau=2.0, eps=1e-8):
    # NSD_tau = (|Sp within tau of Sg| + |Sg within tau of Sp|) / (|Sp| + |Sg|)
    if pred_surf_n == 0 and gt_surf_n == 0:
        return 1.0
    if pred_surf_n == 0 or gt_surf_n == 0:
        return 0.0
    sp_hit = int((gt_dt[pred_surf] <= tau).sum())
    sg_hit = int((pred_dt[gt_surf] <= tau).sum())
    return float((sp_hit + sg_hit) / (pred_surf_n + gt_surf_n + eps))

def calculate_per_image_metrics(pred_masks, gt_masks, iou_thresholds=[0.5, 0.75],
                                nsd_tau=2.0, nsd_kernel=3):
    """
    Compute per-image matching stats (TP/FP/FN) and quality metrics (DSC/NSD).
    AP is NOT computed here — dataset-level AP is computed in calculate_dataset_ap.
    """
    results = {}
    pred_sorted = sorted(pred_masks, key=lambda x: x['score'], reverse=True)

    pred_bool_list = [_to_bool_mask(p['mask']) for p in pred_sorted]
    gt_bool_list = [_to_bool_mask(g) for g in gt_masks]

    iou_mat = compute_iou_matrix(pred_bool_list, gt_bool_list)

    pred_surfs, pred_dts, pred_surf_ns = _precompute_surface_dt(pred_bool_list, kernel_size=nsd_kernel)
    gt_surfs, gt_dts, gt_surf_ns = _precompute_surface_dt(gt_bool_list, kernel_size=nsd_kernel)

    for threshold in iou_thresholds:
        tp = 0
        fp = 0
        matched_gt = set()

        dsc_per_gt = np.zeros(len(gt_bool_list), dtype=np.float32)
        nsd_per_gt = np.zeros(len(gt_bool_list), dtype=np.float32)
        dsc_tp_list = []
        nsd_tp_list = []

        for pj in range(len(pred_sorted)):
            max_iou = 0.0
            best_gt_idx = -1
            for gt_idx in range(len(gt_bool_list)):
                if gt_idx in matched_gt:
                    continue
                iou_val = float(iou_mat[pj, gt_idx])
                if iou_val > max_iou:
                    max_iou = iou_val
                    best_gt_idx = gt_idx

            if max_iou >= threshold and best_gt_idx >= 0:
                tp += 1
                matched_gt.add(best_gt_idx)
                dsc = calculate_dice(pred_bool_list[pj], gt_bool_list[best_gt_idx])
                nsd = calculate_nsd_from_precomp(
                    pred_surfs[pj], pred_dts[pj], pred_surf_ns[pj],
                    gt_surfs[best_gt_idx], gt_dts[best_gt_idx], gt_surf_ns[best_gt_idx],
                    tau=nsd_tau
                )
                dsc_tp_list.append(dsc)
                nsd_tp_list.append(nsd)
                dsc_per_gt[best_gt_idx] = dsc
                nsd_per_gt[best_gt_idx] = nsd
            else:
                fp += 1

        fn = len(gt_masks) - len(matched_gt)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        results[f'IoU@{threshold}'] = {
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'tp': tp,
            'fp': fp,
            'fn': fn,
            # DSC/NSD averaged over matched pairs (TP-only)
            'sum_dsc_tp': float(np.sum(dsc_tp_list)),
            'sum_nsd_tp': float(np.sum(nsd_tp_list)),
            'num_tp': int(tp),
            # DSC/NSD averaged over all GT (unmatched GT get 0)
            'sum_dsc_per_gt': float(dsc_per_gt.sum()),
            'sum_nsd_per_gt': float(nsd_per_gt.sum()),
            'nsd_tau': float(nsd_tau),
            'nsd_kernel': int(nsd_kernel),
        }

    all_ious = [
        max((float(iou_mat[pj, gj]) for gj in range(len(gt_bool_list))), default=0.0)
        for pj in range(len(pred_sorted))
    ]
    results['mean_iou'] = float(np.mean(all_ious)) if all_ious else 0.0
    results['num_pred'] = len(pred_masks)
    results['num_gt'] = len(gt_masks)
    return results

def calculate_dataset_ap(all_pred_masks, all_gt_masks, iou_threshold=0.5):
    """Compute dataset-level AP with 101-point interpolation (COCO-style)."""
    all_preds = []
    for img_id, pred_list in enumerate(all_pred_masks):
        for pred in pred_list:
            all_preds.append({
                'mask': pred['mask'],
                'score': pred['score'],
                'image_id': img_id
            })
    
    if len(all_preds) == 0:
        return 0.0
    
    all_preds = sorted(all_preds, key=lambda x: x['score'], reverse=True)
    matched_gt_per_image = [set() for _ in range(len(all_gt_masks))]
    
    tp_list = []
    fp_list = []
    
    for pred in all_preds:
        pred_mask = pred['mask']
        img_id = pred['image_id']
        gt_masks = all_gt_masks[img_id]
        matched_gt = matched_gt_per_image[img_id]
        
        max_iou = 0
        best_gt_idx = -1
        
        for gt_idx, gt_mask in enumerate(gt_masks):
            if gt_idx in matched_gt:
                continue
            iou = calculate_iou(pred_mask, gt_mask)
            if iou > max_iou:
                max_iou = iou
                best_gt_idx = gt_idx
        
        if max_iou >= iou_threshold and best_gt_idx >= 0:
            tp_list.append(1)
            fp_list.append(0)
            matched_gt.add(best_gt_idx)
        else:
            tp_list.append(0)
            fp_list.append(1)
    
    tp_cumsum = np.cumsum(tp_list)
    fp_cumsum = np.cumsum(fp_list)
    
    total_gt = sum(len(gt_masks) for gt_masks in all_gt_masks)
    
    if total_gt == 0:
        return 0.0
    
    precisions = tp_cumsum / (tp_cumsum + fp_cumsum)
    recalls = tp_cumsum / total_gt
    
    recalls_101 = np.linspace(0, 1, 101)
    precisions_interp = np.zeros(101)
    
    for i, r in enumerate(recalls_101):
        if np.any(recalls >= r):
            precisions_interp[i] = np.max(precisions[recalls >= r])
        else:
            precisions_interp[i] = 0
    
    ap = np.mean(precisions_interp)
    return ap


# ============================================================
# Output saving
# ============================================================
def save_individual_instance_masks(image_rgb, all_masks, output_dir, image_name):
    """Save per-instance mask images and overlays."""
    instance_masks_dir = os.path.join(output_dir, f"{image_name}_instance_masks")
    os.makedirs(instance_masks_dir, exist_ok=True)
    
    height, width = image_rgb.shape[:2]
    colors = generate_distinct_colors(len(all_masks))
    
    for i, mask_data in enumerate(all_masks):
        mask = mask_data['mask']
        seed_id = mask_data['seed_id']
        score = mask_data.get('score', 0.0)
        color = colors[i]
        
        bgr_color = (int(color[2]*255), int(color[1]*255), int(color[0]*255))
        
        binary_mask = np.zeros((height, width), dtype=np.uint8)
        binary_mask[mask] = 255
        mask_filename = os.path.join(instance_masks_dir, f"hair_{seed_id:03d}_mask.png")
        cv2.imwrite(mask_filename, binary_mask)
        
        colored_mask = np.zeros((height, width, 3), dtype=np.uint8)
        colored_mask[mask] = bgr_color
        colored_mask_filename = os.path.join(instance_masks_dir, f"hair_{seed_id:03d}_colored_mask.png")
        cv2.imwrite(colored_mask_filename, colored_mask)
        
        overlay = image_rgb.copy()
        overlay[mask] = (overlay[mask] * 0.6 + np.array([color[0]*255, color[1]*255, color[2]*255]) * 0.4).astype(np.uint8)
        
        if 'pos_points' in mask_data:
            for pt in mask_data['pos_points']:
                cv2.circle(overlay, (int(pt[0]), int(pt[1])), 6, (255, 255, 255), -1)
                cv2.circle(overlay, (int(pt[0]), int(pt[1])), 4, (0, 255, 0), -1)
        
        if 'neg_points' in mask_data:
            for pt in mask_data['neg_points']:
                cv2.drawMarker(overlay, (int(pt[0]), int(pt[1])), (0, 0, 255), cv2.MARKER_CROSS, 8, 2)
        
        info_text = f"ID:{seed_id} | Score:{score:.3f}"
        cv2.putText(overlay, info_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        overlay_filename = os.path.join(instance_masks_dir, f"hair_{seed_id:03d}_overlay.png")
        cv2.imwrite(overlay_filename, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    
    return instance_masks_dir


def save_combined_masks(image_rgb, all_masks, output_dir, image_name):
    """Save the combined (all-instance) mask and overlay."""
    height, width = image_rgb.shape[:2]
    colors = generate_distinct_colors(len(all_masks))
    
    combined_mask_binary = np.zeros((height, width), dtype=np.uint8)
    combined_mask_colored = np.zeros((height, width, 3), dtype=np.uint8)
    overlay_combined = image_rgb.copy()
    
    for i, mask_data in enumerate(all_masks):
        mask = mask_data['mask']
        color = colors[i]
        bgr_color = (int(color[2]*255), int(color[1]*255), int(color[0]*255))
        
        combined_mask_binary[mask] = 255
        combined_mask_colored[mask] = bgr_color
        overlay_combined[mask] = (overlay_combined[mask] * 0.6 + np.array([color[0]*255, color[1]*255, color[2]*255]) * 0.4).astype(np.uint8)
    
    for i, mask_data in enumerate(all_masks):
        color = colors[i]
        bgr_color = (int(color[2]*255), int(color[1]*255), int(color[0]*255))
        
        if 'pos_points' in mask_data:
            for pt in mask_data['pos_points']:
                cv2.circle(overlay_combined, (int(pt[0]), int(pt[1])), 5, (255, 255, 255), -1)
                cv2.circle(overlay_combined, (int(pt[0]), int(pt[1])), 3, bgr_color, -1)
        
        if 'neg_points' in mask_data:
            for pt in mask_data['neg_points']:
                cv2.drawMarker(overlay_combined, (int(pt[0]), int(pt[1])), (0, 0, 255), cv2.MARKER_CROSS, 6, 1)
    
    binary_path = os.path.join(output_dir, f"{image_name}_combined_mask.png")
    colored_path = os.path.join(output_dir, f"{image_name}_colored_combined_mask.png")
    overlay_path = os.path.join(output_dir, f"{image_name}_combined_overlay.png")
    
    cv2.imwrite(binary_path, combined_mask_binary)
    cv2.imwrite(colored_path, combined_mask_colored)
    cv2.imwrite(overlay_path, cv2.cvtColor(overlay_combined, cv2.COLOR_RGB2BGR))
    
    return binary_path, colored_path, overlay_path


def save_trajectories_visualization(image_rgb, prompts_results, save_path):
    """Save a trajectory visualisation for the given image."""
    fig, ax = plt.subplots(1, 1, figsize=(14, 12))
    ax.imshow(image_rgb)
    
    colors = generate_distinct_colors(len(prompts_results))
    
    for i, res in enumerate(prompts_results):
        if res is None or 'path_ds_global' not in res:
            continue
        
        path_ds = res['path_ds_global']
        ds = res['ds']
        
        if len(path_ds) < 2:
            continue
        
        path_full = [(x * ds, y * ds) for (x, y) in path_ds]
        xs = [p[0] for p in path_full]
        ys = [p[1] for p in path_full]
        ax.plot(xs, ys, '-', color=colors[i], linewidth=2.5, alpha=0.85)
        
        seed = res['seed']
        ax.plot(seed[0], seed[1], 'o', color=colors[i], markersize=10, markeredgecolor='white', markeredgewidth=2.5)
        ax.text(seed[0], seed[1]-20, f"{i}", fontsize=10, color='white', weight='bold',
                bbox=dict(boxstyle='round,pad=0.4', facecolor=colors[i], alpha=0.9))
    
    ax.axis('off')
    ax.set_title(f'Hair Trajectories - Module2 ({len([r for r in prompts_results if r is not None])} tracks)',
                fontsize=16, weight='bold')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close('all')


# ============================================================
# Per-image inference
# ============================================================
def process_single_image(
    image_path,
    output_dir,
    heatmap_model,
    mean,
    std,
    segmentor,
    heatmap_target_size=(960, 1280),
    device="cuda:0",
    n_pos=5,
    neg_radius_full=150,
    priornet_checkpoint=None,
    priornet_base=32,
):
    image_name = Path(image_path).stem
    out_dir = os.path.join(output_dir, image_name)
    npz_dir = os.path.join(out_dir, "masks_npz")
    
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(npz_dir, exist_ok=True)
    
    image_bgr = cv2.imread(image_path)
    if image_bgr is None:
        print(f"  Cannot read image: {image_path}")
        return None
    
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    H_orig, W_orig = image_rgb.shape[:2]
    
    result = predict_heatmap_and_extract_points(
        model=heatmap_model,
        image_bgr=image_bgr,
        target_size=heatmap_target_size,
        mean=mean,
        std=std,
        point_cfg=DEFAULT_POINT_CFG,
        device=device
    )
    
    points_original = rescale_points_to_original(
        result["points"],
        original_size=(H_orig, W_orig),
        heatmap_size=heatmap_target_size
    )
    seeds_full = [(float(pt[1]), float(pt[0])) for pt in points_original]
    
    if len(seeds_full) == 0:
        print(f"  No seed points detected, skipping.")
        return None
    
    prompts_results = generate_prompts(
        image_bgr=image_bgr,
        seeds_full=seeds_full,
        scores=None,
        n_pos=n_pos,
        neg_radius_full=neg_radius_full,
        crop_scales=(0.5, 0.75, 1.0),
        ckpt_path=priornet_checkpoint,
        device=device,
        base=priornet_base,
    )
    
    valid_items = [(i, r) for i, r in enumerate(prompts_results) if r is not None]
    
    if len(valid_items) == 0:
        print(f"  No valid prompts generated, skipping.")
        return None
    
    save_trajectories_visualization(image_rgb, prompts_results,
                                   os.path.join(out_dir, f'{image_name}_trajectories_module2.png'))
    
    segmentor.set_image(image_rgb)
    
    all_masks = []
    stats = {'total': len(valid_items), 'success': 0, 'failed': 0}
    
    for seed_id, prompt_data in valid_items:
        pos_points = np.array(prompt_data['pos_points'], dtype=np.float32)
        neg_points = np.array(prompt_data['neg_points'], dtype=np.float32)
        
        if len(neg_points) > 0:
            point_coords = np.vstack([pos_points, neg_points])
            point_labels = np.hstack([
                np.ones(len(pos_points), dtype=np.int32),
                np.zeros(len(neg_points), dtype=np.int32)
            ])
        else:
            point_coords = pos_points
            point_labels = np.ones(len(pos_points), dtype=np.int32)
        
        try:
            masks, scores, logits = segmentor.predict(
                point_coords=point_coords,
                point_labels=point_labels,
                box=None,
                multimask_output=True
            )
            
            best_idx = np.argmax(scores)
            best_mask = masks[best_idx]
            best_score = scores[best_idx]
            
            mask_area = int(np.sum(best_mask))
            if mask_area < 10 or mask_area > 200000:
                stats['failed'] += 1
                continue
            
            hair_id = f"{image_name}_{len(all_masks):03d}"
            
            all_masks.append({
                'mask': best_mask,
                'score': float(best_score),
                'seed_id': seed_id,
                'hair_id': hair_id,
                'seed': prompt_data['seed'],
                'pos_points': prompt_data['pos_points'],
                'neg_points': prompt_data['neg_points'],
                'path_ds_global': prompt_data.get('path_ds_global', []),
            })
            
            stats['success'] += 1
            
        except Exception as e:
            stats['failed'] += 1
            continue
    
    if len(all_masks) == 0:
        print(f"  No successful segmentations, skipping.")
        return None
    
    save_individual_instance_masks(image_rgb, all_masks, out_dir, image_name)
    save_combined_masks(image_rgb, all_masks, out_dir, image_name)
    
    mask_path = os.path.join(npz_dir, f'{image_name}_masks.npz')
    save_masks(all_masks, mask_path)
    
    stats_data = {
        'image_name': image_name,
        'image_size': [H_orig, W_orig],
        'num_seeds_detected': len(seeds_full),
        'num_valid_items': len(valid_items),
        'num_successful_masks': stats['success'],
        'num_failed': stats['failed'],
        'masks': [
            {
                'seed_id': m['seed_id'],
                'hair_id': m['hair_id'],
                'score': m['score'],
                'area': int(np.sum(m['mask'])),
                'num_pos_points': len(m['pos_points']),
                'num_neg_points': len(m['neg_points']),
            }
            for m in all_masks
        ]
    }
    
    stats_path = os.path.join(npz_dir, f'{image_name}_stats.json')
    with open(stats_path, 'w') as f:
        json.dump(stats_data, f, indent=2)
    
    return {
        'image_name': image_name,
        'stats': stats,
        'mask_path': mask_path,
        'num_masks': len(all_masks)
    }


# ============================================================
# Main pipeline
# ============================================================
def batch_process_and_evaluate(args):

    heatmap_checkpoint = args.heatmap_checkpoint
    heatmap_arch = args.heatmap_arch
    heatmap_target_size = tuple(args.heatmap_target_size)
    sam_checkpoint = args.sam_checkpoint
    device = args.device

    images_dir = Path(args.images_dir)
    labels_dir = Path(args.labels_dir)
    output_dir = Path(args.output_dir)
    npz_dir = output_dir / "npz"
    eval_dir = output_dir / "evaluation"
    
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(npz_dir, exist_ok=True)
    os.makedirs(eval_dir, exist_ok=True)
    
    image_files = sorted(images_dir.glob('*.jpg')) + sorted(images_dir.glob('*.png'))
    
    print("\n" + "=" * 80)
    print("Batch Inference + Evaluation")
    print("=" * 80)
    print(f"Images : {images_dir}")
    print(f"Labels : {labels_dir}")
    print(f"Output : {output_dir}")
    print(f"Found {len(image_files)} images")
    print("=" * 80 + "\n")
    
    print("[1/3] Loading models...")
    heatmap_model, mean, std = load_heatmap_model(
        checkpoint_path=heatmap_checkpoint,
        arch=heatmap_arch,
        device=device
    )
    segmentor = SamHairSegmentor(sam_checkpoint,model_type="vit_h", device=device)
    print("Models loaded.\n")
    
    print("[2/3] Running inference...")
    all_results = []
    total_success = 0
    total_failed = 0
    
    for image_file in tqdm(image_files, desc="inference"):
        result = process_single_image(
            image_path=str(image_file),
            output_dir=str(output_dir),
            heatmap_model=heatmap_model,
            mean=mean,
            std=std,
            segmentor=segmentor,
            heatmap_target_size=heatmap_target_size,
            device=device,
            n_pos=args.n_pos,
            neg_radius_full=args.neg_radius_full,
            priornet_checkpoint=args.priornet_checkpoint,
            priornet_base=args.priornet_base,
        )
        
        if result is not None:
            all_results.append(result)
            total_success += result['stats']['success']
            total_failed += result['stats']['failed']
    
    print(f"\nInference done.")
    print(f"  Processed: {len(all_results)}/{len(image_files)} images")
    print(f"  Instances: {total_success} succeeded, {total_failed} failed\n")
    
    print("[3/3] Evaluating...")
    print("-" * 80)
    
    per_image_results = {}
    all_pred_masks = []
    all_gt_masks = []
    all_results_dict = defaultdict(list)
    
    for idx, image_file in enumerate(tqdm(image_files, desc="evaluation")):
        image_name = image_file.stem
        label_folder = labels_dir / image_name
        mask_npz_file = output_dir / image_name / "masks_npz" / f"{image_name}_masks.npz"
        
        if not label_folder.exists():
            continue
        
        gt_masks = load_ground_truth_masks(label_folder)
        
        if not mask_npz_file.exists():
            continue
        
        pred_masks = load_predicted_masks(str(mask_npz_file))
        
        if len(gt_masks) == 0 or len(pred_masks) == 0:
            continue
        
        all_pred_masks.append(pred_masks)
        all_gt_masks.append(gt_masks)
        
        # compute per-image matching stats (TP/FP/FN, DSC, NSD)
        results = calculate_per_image_metrics(pred_masks, gt_masks, args.iou_thresholds,
                                              nsd_tau=args.nsd_tau, nsd_kernel=args.nsd_kernel)

        per_image_results[image_name] = results

        for threshold in args.iou_thresholds:
            key = f'IoU@{threshold}'
            all_results_dict[f'{key}_precision'].append(results[key]['precision'])
            all_results_dict[f'{key}_recall'].append(results[key]['recall'])
            all_results_dict[f'{key}_f1'].append(results[key]['f1'])
            all_results_dict[f'{key}_tp'].append(results[key]['tp'])
            all_results_dict[f'{key}_fp'].append(results[key]['fp'])
            all_results_dict[f'{key}_fn'].append(results[key]['fn'])
            all_results_dict[f'{key}_sum_dsc_tp'].append(results[key]['sum_dsc_tp'])
            all_results_dict[f'{key}_sum_nsd_tp'].append(results[key]['sum_nsd_tp'])
            all_results_dict[f'{key}_num_tp'].append(results[key]['num_tp'])
            all_results_dict[f'{key}_sum_dsc_per_gt'].append(results[key]['sum_dsc_per_gt'])
            all_results_dict[f'{key}_sum_nsd_per_gt'].append(results[key]['sum_nsd_per_gt'])
        all_results_dict['mean_iou'].append(results['mean_iou'])
        all_results_dict['num_pred'].append(results['num_pred'])
        all_results_dict['num_gt'].append(results['num_gt'])
    
    print("\n" + "=" * 80)
    print("Overall Results")
    print("=" * 80)
    
    overall_results = {
        'num_images': len(per_image_results),
        'total_gt': sum(all_results_dict['num_gt']),
        'total_pred': sum(all_results_dict['num_pred'])
    }
    
    total_gt_all = sum(all_results_dict['num_gt'])

    for threshold in args.iou_thresholds:
        key = f'IoU@{threshold}'

        # Dataset-level AP@threshold (COCO-style, 101-point interpolation)
        dataset_ap = calculate_dataset_ap(all_pred_masks, all_gt_masks, threshold)

        # Micro-averaged precision / recall / F1 (sum TP/FP/FN across images)
        total_tp = sum(all_results_dict[f'{key}_tp'])
        total_fp = sum(all_results_dict[f'{key}_fp'])
        total_fn = sum(all_results_dict[f'{key}_fn'])
        micro_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
        micro_recall    = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
        micro_f1        = (2 * micro_precision * micro_recall / (micro_precision + micro_recall)
                           if (micro_precision + micro_recall) > 0 else 0.0)

        # DSC / NSD averaged over matched (TP) pairs
        num_tp_total = sum(all_results_dict[f'{key}_num_tp'])
        dsc_tp = float(np.sum(all_results_dict[f'{key}_sum_dsc_tp']) / num_tp_total) if num_tp_total > 0 else 0.0
        nsd_tp = float(np.sum(all_results_dict[f'{key}_sum_nsd_tp']) / num_tp_total) if num_tp_total > 0 else 0.0

        # DSC / NSD averaged over all GT (unmatched GT contribute 0)
        dsc_per_gt = float(np.sum(all_results_dict[f'{key}_sum_dsc_per_gt']) / total_gt_all) if total_gt_all > 0 else 0.0
        nsd_per_gt = float(np.sum(all_results_dict[f'{key}_sum_nsd_per_gt']) / total_gt_all) if total_gt_all > 0 else 0.0

        overall_results[key] = {
            'AP': dataset_ap,
            'micro_precision': micro_precision,
            'micro_recall': micro_recall,
            'micro_f1': micro_f1,
            'total_tp': total_tp,
            'total_fp': total_fp,
            'total_fn': total_fn,
            # DSC/NSD over TP pairs only
            'dsc_tp': dsc_tp,
            'nsd_tp': nsd_tp,
            # DSC/NSD over all GT (recommended for reporting)
            'dsc_per_gt': dsc_per_gt,
            'nsd_per_gt': nsd_per_gt,
            'nsd_tau': float(args.nsd_tau),
            'nsd_kernel': int(args.nsd_kernel),
        }

        print(f"\n--- {key} ---")
        print(f"  AP@{threshold}  (dataset-level, 101-pt): {dataset_ap:.4f}")
        print(f"  Precision (micro): {micro_precision:.4f}")
        print(f"  Recall    (micro): {micro_recall:.4f}")
        print(f"  F1        (micro): {micro_f1:.4f}")
        print(f"  DSC  (TP-matched): {dsc_tp:.4f}  |  DSC (all GT): {dsc_per_gt:.4f}")
        print(f"  NSD@{args.nsd_tau:g}px (TP-matched): {nsd_tp:.4f}  |  NSD (all GT): {nsd_per_gt:.4f}")

    overall_results['mean_iou'] = float(np.mean(all_results_dict['mean_iou']))
    print(f"\nMean IoU (pred-to-GT best match): {overall_results['mean_iou']:.4f}")
    print(f"Images evaluated : {overall_results['num_images']}")
    print(f"Total GT instances: {overall_results['total_gt']}")
    print(f"Total predictions : {overall_results['total_pred']}")

    # 4. Save results
    eval_json = {
        'overall': overall_results,
        'per_image': per_image_results
    }
    
    eval_json_path = eval_dir / 'evaluation_results.json'
    with open(eval_json_path, 'w', encoding='utf-8') as f:
        json.dump(eval_json, f, indent=2, ensure_ascii=False)
    print(f"Evaluation results: {eval_json_path}")
    
    # Save batch processing stats
    batch_stats = {
        'total_images': len(image_files),
        'processed_images': len(all_results),
        'total_instances': total_success,
        'failed_instances': total_failed,
        'results': all_results
    }
    
    batch_stats_path = output_dir / 'batch_stats.json'
    with open(batch_stats_path, 'w') as f:
        json.dump(batch_stats, f, indent=2)
    print(f"Batch stats: {batch_stats_path}")
    
    print("\n" + "=" * 80)
    print("Done.")
    print("=" * 80)
    print(f"Output: {output_dir}")
    print(f"Evaluation: {eval_dir}")
    print("=" * 80)


def parse_args():
    parser = argparse.ArgumentParser(description='Hair instance segmentation — batch inference + evaluation')

    # I/O
    parser.add_argument('--images_dir', type=str, required=True,
                       help='Directory of test images (.jpg / .png)')
    parser.add_argument('--labels_dir', type=str, required=True,
                       help='Directory of ground-truth instance masks (one sub-folder per image)')
    parser.add_argument('--output_dir', type=str, default='output',
                       help='Output directory for masks and evaluation results')

    # Model checkpoints
    parser.add_argument('--heatmap_checkpoint', type=str, required=True,
                       help='Path to heatmap model checkpoint (.pth)')
    parser.add_argument('--heatmap_arch', type=str, default='resnet50',
                       choices=['resnet50', 'resnet101'],
                       help='Heatmap model architecture')
    parser.add_argument('--heatmap_target_size', type=int, nargs=2, default=[960, 1280],
                       metavar=('H', 'W'),
                       help='Input resolution for the heatmap model')
    parser.add_argument('--sam_checkpoint', type=str, required=True,
                       help='Path to SAM checkpoint (sam_vit_h_*.pth)')
    parser.add_argument('--priornet_checkpoint', type=str, required=True,
                       help='Path to PriorNet checkpoint (best.pt from stage-2 training)')
    parser.add_argument('--priornet_base', type=int, default=32,
                       help='PriorNet base channel width (must match the trained model)')
    parser.add_argument('--device', type=str, default='cuda:0',
                       help='Compute device, e.g. cuda:0 or cpu')

    # Prompt generation
    parser.add_argument('--n_pos', type=int, default=5,
                       help='Number of positive SAM prompt points per instance')
    parser.add_argument('--neg_radius_full', type=int, default=150,
                       help='Radius (pixels, full resolution) for negative point sampling')

    # Evaluation
    parser.add_argument('--iou_thresholds', type=float, nargs='+', default=[0.5, 0.75],
                       help='IoU thresholds for AP / precision / recall evaluation')
    parser.add_argument('--nsd_tau', type=float, default=2.0,
                       help='NSD tolerance in pixels')
    parser.add_argument('--nsd_kernel', type=int, default=3,
                       help='Morphological kernel size for surface extraction (NSD)')
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    batch_process_and_evaluate(args)
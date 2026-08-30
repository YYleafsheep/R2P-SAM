"""Visualisation utilities for segmentation and tracking results."""
import os
import numpy as np
import matplotlib.pyplot as plt
import cv2


def visualize_results(image, masks, tracking_results, save_path):
    """
    Save a side-by-side figure showing trajectories and SAM masks.

    Args:
        image: RGB image (H, W, 3) uint8.
        masks: List of mask dicts (keys: 'mask', 'points').
        tracking_results: List of trajectory dicts.
        save_path: Output file path (.png).
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 10))

    ax1.imshow(image)
    ax1.set_title('Hair trajectories', fontsize=14)
    tracking_colors = generate_distinct_colors(len(tracking_results))

    for i, result in enumerate(tracking_results):
        if 'hair_trajectory' in result:
            trajectory = result['hair_trajectory']
        elif 'start' in result and 'middle' in result and 'end' in result:
            trajectory = [np.array(result['start']),
                          np.array(result['middle']),
                          np.array(result['end'])]
        else:
            continue

        original_point = result['original_point']
        color = tracking_colors[i]

        if len(trajectory) > 1:
            traj_array = np.array(trajectory)
            ax1.plot(traj_array[:, 0], traj_array[:, 1],
                     color=color, linewidth=2, alpha=0.8)
            ax1.plot(original_point[0], original_point[1], 'o',
                     color=color, markersize=6, markeredgecolor='black')

    ax2.imshow(image)
    ax2.set_title('SAM segmentation', fontsize=14)
    mask_colors = generate_distinct_colors(len(masks))

    for i, mask_data in enumerate(masks):
        mask = mask_data['mask']
        color = mask_colors[i]
        colored_mask = np.zeros((mask.shape[0], mask.shape[1], 4))
        colored_mask[mask] = (*color[:3], 0.4)
        ax2.imshow(colored_mask)

        if 'points' in mask_data and mask_data['points'] is not None:
            points = mask_data['points']
            if len(points) > 0:
                ax2.plot(points[:, 0], points[:, 1], 'o',
                         color=color, markersize=6,
                         markeredgecolor='white', markeredgewidth=1)

    ax1.axis('off')
    ax2.axis('off')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    save_individual_masks_and_combined(image, masks, save_path)


def generate_distinct_colors(n):
    """
    Generate n visually distinct RGBA colours.

    Uses tab10 for n<=10, tab20 for n<=20, and HSV otherwise.

    Returns:
        (n, 4) float32 RGBA array.
    """
    if n == 0:
        return np.array([])
    if n <= 10:
        return plt.cm.tab10(np.linspace(0, 1, n))
    elif n <= 20:
        return plt.cm.tab20(np.linspace(0, 1, n))
    else:
        return plt.cm.hsv(np.linspace(0, 0.95, n))


def save_individual_masks_and_combined(image, masks, base_save_path):
    """
    Save per-instance binary/coloured masks and a combined overlay.

    Outputs are written next to base_save_path in a sub-directory named
    `<base_name>_individual_masks/`.

    Args:
        image: RGB image (H, W, 3) uint8.
        masks: List of mask dicts (keys: 'mask', 'hair_id', 'score', 'points').
        base_save_path: Path used to derive the output directory and filenames.
    """
    save_dir = os.path.dirname(base_save_path)
    base_name = os.path.splitext(os.path.basename(base_save_path))[0]
    masks_dir = os.path.join(save_dir, f"{base_name}_individual_masks")
    os.makedirs(masks_dir, exist_ok=True)

    height, width = image.shape[:2]
    combined_mask = np.zeros((height, width), dtype=np.uint8)
    colored_combined_mask = np.zeros((height, width, 3), dtype=np.uint8)
    colors = generate_distinct_colors(len(masks))

    for i, mask_data in enumerate(masks):
        mask = mask_data['mask']
        hair_id = mask_data['hair_id']
        score = mask_data.get('score', 0.0)
        color = colors[i]
        bgr_color = (int(color[2]*255), int(color[1]*255), int(color[0]*255))

        # binary mask
        individual_mask = np.zeros((height, width), dtype=np.uint8)
        individual_mask[mask] = 255
        cv2.imwrite(os.path.join(masks_dir, f"hair_{hair_id:03d}_mask.png"), individual_mask)

        # coloured mask
        colored_mask = np.zeros((height, width, 3), dtype=np.uint8)
        colored_mask[mask] = bgr_color
        cv2.imwrite(os.path.join(masks_dir, f"hair_{hair_id:03d}_colored_mask.png"), colored_mask)

        # overlay
        overlay = image.copy()
        overlay[mask] = (
            overlay[mask] * 0.6 +
            np.array([color[0]*255, color[1]*255, color[2]*255]) * 0.4
        ).astype(np.uint8)

        if 'points' in mask_data and mask_data['points'] is not None:
            for j, pt in enumerate(mask_data['points']):
                cv2.circle(overlay, (int(pt[0]), int(pt[1])), 6, (255, 255, 255), -1)
                cv2.circle(overlay, (int(pt[0]), int(pt[1])), 4, (0, 0, 255), -1)
                if j == 0:
                    cv2.putText(overlay, 'S', (int(pt[0])+10, int(pt[1])-10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

        cv2.putText(overlay, f"Hair {hair_id} | Score: {score:.3f}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.imwrite(os.path.join(masks_dir, f"hair_{hair_id:03d}_overlay.png"),
                    cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

        combined_mask[mask] = 255
        colored_combined_mask[mask] = bgr_color

    # combined outputs
    combined_mask_path = os.path.join(save_dir, f"{base_name}_combined_mask.png")
    colored_combined_mask_path = os.path.join(save_dir, f"{base_name}_colored_combined_mask.png")
    cv2.imwrite(combined_mask_path, combined_mask)
    cv2.imwrite(colored_combined_mask_path, colored_combined_mask)

    overlay_combined = image.copy()
    for i, mask_data in enumerate(masks):
        mask = mask_data['mask']
        color = colors[i]
        overlay_combined[mask] = (
            overlay_combined[mask] * 0.6 +
            np.array([color[0]*255, color[1]*255, color[2]*255]) * 0.4
        ).astype(np.uint8)

    for i, mask_data in enumerate(masks):
        if 'points' in mask_data and mask_data['points'] is not None:
            color = colors[i]
            bgr_color = (int(color[2]*255), int(color[1]*255), int(color[0]*255))
            for pt in mask_data['points']:
                cv2.circle(overlay_combined, (int(pt[0]), int(pt[1])), 5, (255, 255, 255), -1)
                cv2.circle(overlay_combined, (int(pt[0]), int(pt[1])), 3, bgr_color, -1)

    overlay_combined_path = os.path.join(save_dir, f"{base_name}_combined_overlay.png")
    cv2.imwrite(overlay_combined_path, cv2.cvtColor(overlay_combined, cv2.COLOR_RGB2BGR))

    print(f"Saved {len(masks)} instance masks to: {masks_dir}")
    print(f"Combined mask : {combined_mask_path}")
    print(f"Combined overlay: {overlay_combined_path}")
# Hair Instance Segmentation

End-to-end pipeline for hair instance segmentation using a heatmap-based seed detector, PriorNet trajectory tracker, and SAM-based mask predictor.


## Repository Structure

```
.
├── evaluate.py                  # Main entry point: inference + evaluation
├── requirements.txt
├── models/
│   └── model.py                 # Heatmap model architectures 
├── heatmap_point/
│   └── heatmap_generator.py     # Heatmap inference + seed point extraction
├── hair_tracking/
│   └── hair.py                  # PriorNet trajectory tracing + prompt generation
├── segmentation/
│   └── sam_segmentor.py         # SAM wrapper
└── utils/
    ├── visualization.py
    └── io_utils.py
```

## Installation

```bash
pip install -r requirements.txt

# Install SAM separately
pip install git+https://github.com/facebookresearch/segment-anything.git
```

## Required Model Weights

| Model | Description | How to obtain |
|---|---|---|
| Heatmap model | ResNet50-based seed detector | [Google Drive](https://drive.google.com/file/d/1OqaUjROgYJmPPi2Ak9oQ8234iTz05FH6/view?usp=drive_link) |
| PriorNet | UNet-based trajectory prior | To be released upon publication |
| SAM ViT-H | Segment Anything (ViT-H) | [Download from Meta](https://github.com/facebookresearch/segment-anything#model-checkpoints) |

## Usage

```bash
python evaluate.py \
    --images_dir /path/to/test/images \
    --labels_dir /path/to/test/png_labels \
    --output_dir /path/to/output \
    --heatmap_checkpoint /path/to/heatmap.pth \
    --heatmap_arch resnet50 \
    --sam_checkpoint /path/to/sam_vit_h.pth \
    --priornet_checkpoint /path/to/priornet_best.pt \
    --device cuda:0 \
    --n_pos 5 \
    --neg_radius_full 150 \
    --iou_thresholds 0.5 0.75 \
    --nsd_tau 2.0 \
    --nsd_kernel 3
```

## Evaluation Protocol

- **AP@0.5 / AP@0.75**: dataset-level average precision with 101-point interpolation (COCO-style). All predictions are globally ranked by SAM confidence score; IoU matching uses greedy one-to-one assignment.

## Label Format

Labels are annotated using **LabelMe** and saved as JSON files with the following structure:

```json
{
  "version": "5.5.0",
  "flags": {},
  "shapes": [
    {
      "label": "1",
      "points": [
        [x1, y1],
        [x2, y2],
        [x3, y3],
        ...
      ]
    }
  ]
}
```

**Field Descriptions:**

- `version`: LabelMe version number
- `flags`: Additional flags (typically empty)
- `shapes`: Array of hair instance annotations
  - `label`: Instance identifier (e.g., "1", "2", etc.)
  - `points`: Ordered sequence of [x, y] pixel coordinates tracing the hair trajectory from root to tip

**Example:** A single hair instance labeled "1" with 11 keypoints tracing the hair path from scalp to end.

## Release Timeline

| Content | Status |
|---------|--------|
| Inference & evaluation code | Released |
| Heatmap seed checkpoint | Released |
| Sample test images & labels | Released |
| Detector checkpoint | Coming Soon |
| Training code | Coming Soon |
| PriorNet checkpoint | Coming Soon |
| Full test dataset | Coming Soon |

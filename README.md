# Stereo-Informed Monocular Concrete Crack-Depth Estimation

Official implementation resources for the study:

**Monocular Concrete Crack-Depth Estimation through Stereo-Informed Synthetic Learning and Mask-Guided Supervision**

This repository provides the trained model, RGB-only inference code, and representative data for monocular metric crack-depth estimation from a single RGB image.

## Overview

The framework is based on a modified Depth Anything V2 architecture with a DINOv2 ViT-B encoder and CBAM-enhanced DPT decoder.

The model uses **RGB images only during inference**. Crack masks and stereo-validity information are used during model development for mask-guided supervision and are not network inputs.

The predicted normalized depth is converted to a metric crack-depth range of **0–15 mm**.

## Repository Structure

```text
stereo-informed-monocular-crack-depth/
├── inference/
│   ├── inference.py
│   └── README.md
├── model/
│   └── README.md
├── sample_data/
│   ├── rgb/
│   ├── reference_depth/
│   └── masks/
├── evaluation/
├── results/
├── requirements.txt
└── README.md
```

## Installation

Clone the repository and install the required Python packages:

```bash
git clone https://github.com/mike361/stereo-informed-monocular-crack-depth.git
cd stereo-informed-monocular-crack-depth
pip install -r requirements.txt
```

## Trained Model

The trained checkpoint is available under **Releases**:

- Release: `v1.0`
- Checkpoint: `best_mae.pth`

Download `best_mae.pth` before running inference.

## Inference

Run inference on a single RGB image:

```bash
python inference/inference.py \
    --input sample_data/rgb/example.jpg \
    --checkpoint best_mae.pth \
    --output results/example_outputs
```

Or run inference on all supported RGB images in a directory:

```bash
python inference/inference.py \
    --input sample_data/rgb \
    --checkpoint best_mae.pth \
    --output results/example_outputs
```

Default inference settings:

- Tile size: 518 × 518 pixels
- Tile overlap: 128 pixels
- Input: RGB only
- Output range: 0–15 mm

## Output

For each input image, the inference script produces:

```text
<image>_depth_mm.npy
<image>_depth_mm.png
```

The `.npy` file contains floating-point depth values directly in millimetres.

The 16-bit PNG stores depth using:

```text
depth (mm) = pixel value / 100
```

## Data

Representative RGB images and corresponding reference data are provided in `sample_data/`.

The complete experimental dataset is not distributed through this repository. Additional experimental data may be available from the corresponding author upon reasonable request, subject to applicable data-sharing restrictions.

## Citation

If you use this repository, model, or associated data, please cite the corresponding paper. Full citation information will be added following publication.

## License

Please refer to the repository license and applicable licenses of the underlying Depth Anything V2 components.

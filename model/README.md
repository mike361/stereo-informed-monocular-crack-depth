# Trained Model

The trained checkpoint for the proposed monocular concrete crack-depth estimation model is provided through the GitHub Releases section of this repository.

## Model

- **Checkpoint:** `best_mae.pth`
- **Architecture:** Modified Depth Anything V2
- **Encoder:** DINOv2 ViT-B
- **Decoder:** CBAM-enhanced DPT
- **Input:** RGB image
- **Input channels:** 3
- **Inference tile size:** 518 × 518 pixels
- **Output:** Metric crack-depth prediction
- **Depth range:** 0–15 mm

The crack mask is not used as a network input. Crack and stereo-validity masks were used during model development for mask-guided supervision.

## Download

The trained checkpoint can be downloaded from the **Releases** section of this repository:

**Release:** `v1.0`  
**File:** `best_mae.pth`

After downloading, provide the checkpoint path to the inference script using the `--checkpoint` argument.

Example:

```bash
python inference/inference.py \
    --input sample_data/rgb \
    --checkpoint best_mae.pth \
    --output results/example_outputs
```

The inference script accepts either a single RGB image or a directory containing RGB images.

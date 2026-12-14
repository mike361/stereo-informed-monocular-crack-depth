#!/usr/bin/env python3

"""
RGB-only inference for monocular concrete crack-depth estimation.

The model takes a single RGB image as input and predicts a metric
depth map in millimetres.

Model:
    Modified Depth Anything V2
    Encoder: DINOv2 ViT-B
    Decoder: CBAM-enhanced DPT
    Output range: 0-15 mm

The image is processed using overlapping 518 x 518 tiles.
No crack mask, stereo-validity mask, or ground-truth depth is
required for inference.
"""

import argparse
import os
from pathlib import Path

import cv2
import numpy as np
import torch

from depth_anything_v2.dpt import DepthAnythingV2


# ============================================================
# CONFIGURATION
# ============================================================

DEPTH_MAX_MM = 15.0

MEAN = np.array(
    [0.485, 0.456, 0.406],
    dtype=np.float32
)

STD = np.array(
    [0.229, 0.224, 0.225],
    dtype=np.float32
)


# ============================================================
# PREPROCESSING
# ============================================================

def preprocess(bgr):
    """
    Convert BGR image to normalized RGB input.
    """

    rgb = cv2.cvtColor(
        bgr,
        cv2.COLOR_BGR2RGB
    ).astype(np.float32) / 255.0

    rgb = (rgb - MEAN) / STD

    return rgb.astype(np.float32)


# ============================================================
# TILE BLENDING
# ============================================================

def blend_weights(tile_size, border=32):
    """
    Generate spatial blending weights for overlapping tiles.
    """

    y, x = np.mgrid[
        0:tile_size,
        0:tile_size
    ].astype(np.float32)

    weights = np.minimum(
        np.minimum(
            x,
            tile_size - 1 - x
        ),
        np.minimum(
            y,
            tile_size - 1 - y
        )
    )

    weights = np.maximum(
        np.clip(
            weights / border,
            0,
            1
        ),
        1e-3
    )

    return weights


# ============================================================
# MODEL
# ============================================================

def load_model(checkpoint_path, device):
    """
    Initialize the modified Depth Anything V2 model and load
    the trained checkpoint.
    """

    model = DepthAnythingV2(
        encoder="vitb",
        features=128,
        out_channels=[
            96,
            192,
            384,
            768
        ],
        max_depth=1.0,
        in_chans=3
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu"
    )

    if "model" in checkpoint:
        checkpoint = checkpoint["model"]

    checkpoint = {
        key.replace("module.", ""): value
        for key, value in checkpoint.items()
    }

    message = model.load_state_dict(
        checkpoint,
        strict=False
    )

    print(
        f"Checkpoint loaded: "
        f"{len(message.missing_keys)} missing keys, "
        f"{len(message.unexpected_keys)} unexpected keys."
    )

    if message.missing_keys:
        print(
            "WARNING - Missing keys:",
            message.missing_keys
        )

    if message.unexpected_keys:
        print(
            "WARNING - Unexpected keys:",
            message.unexpected_keys
        )

    model = model.to(device)
    model.eval()

    return model


# ============================================================
# RGB-ONLY TILED INFERENCE
# ============================================================

def infer_tiled(
    model,
    image,
    tile_size,
    overlap,
    device
):
    """
    Perform RGB-only inference using overlapping tiles.
    """

    height, width = image.shape[:2]

    stride = tile_size - overlap

    if stride <= 0:
        raise ValueError(
            "Overlap must be smaller than tile size."
        )

    padded_height = (
        ((height + stride - 1) // stride)
        * stride
        + overlap
    )

    padded_width = (
        ((width + stride - 1) // stride)
        * stride
        + overlap
    )

    padded_image = cv2.copyMakeBorder(
        image,
        0,
        padded_height - height,
        0,
        padded_width - width,
        cv2.BORDER_REFLECT_101
    )

    prediction_sum = np.zeros(
        (padded_height, padded_width),
        dtype=np.float32
    )

    weight_sum = np.zeros(
        (padded_height, padded_width),
        dtype=np.float32
    )

    weights = blend_weights(
        tile_size,
        max(
            16,
            overlap // 4
        )
    )

    # --------------------------------------------------------
    # Process every RGB tile
    # --------------------------------------------------------

    for y in range(
        0,
        padded_height - tile_size + 1,
        stride
    ):

        for x in range(
            0,
            padded_width - tile_size + 1,
            stride
        ):

            patch = padded_image[
                y:y + tile_size,
                x:x + tile_size
            ]

            patch = preprocess(patch)

            tensor = (
                torch.from_numpy(patch)
                .permute(2, 0, 1)
                .unsqueeze(0)
                .to(device)
            )

            with torch.no_grad():

                prediction = model(tensor)

                if (
                    prediction.ndim == 4
                    and prediction.shape[1] == 1
                ):
                    prediction = prediction[:, 0]

                prediction = (
                    prediction
                    .squeeze()
                    .float()
                    .cpu()
                    .numpy()
                )

            prediction_sum[
                y:y + tile_size,
                x:x + tile_size
            ] += prediction * weights

            weight_sum[
                y:y + tile_size,
                x:x + tile_size
            ] += weights

    # --------------------------------------------------------
    # Merge overlapping predictions
    # --------------------------------------------------------

    prediction = (
        prediction_sum
        / np.maximum(
            weight_sum,
            1e-6
        )
    )

    # Restore original image dimensions
    prediction = prediction[
        :height,
        :width
    ]

    # Network output is normalized to [0, 1]
    prediction = np.clip(
        prediction,
        0.0,
        1.0
    )

    # Convert normalized prediction to millimetres
    depth_mm = (
        prediction
        * DEPTH_MAX_MM
    ).astype(np.float32)

    return depth_mm


# ============================================================
# SAVE OUTPUT
# ============================================================

def save_depth(
    depth_mm,
    output_dir,
    image_name
):
    """
    Save metric depth prediction.

    Two files are produced:

    1. *_depth_mm.npy
       Floating-point depth directly in millimetres.

    2. *_depth_mm.png
       16-bit PNG where:
           depth_mm = pixel_value / 100
    """

    os.makedirs(
        output_dir,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Floating-point metric depth
    # --------------------------------------------------------

    npy_path = os.path.join(
        output_dir,
        f"{image_name}_depth_mm.npy"
    )

    np.save(
        npy_path,
        depth_mm
    )

    # --------------------------------------------------------
    # 16-bit metric depth image
    # --------------------------------------------------------

    depth_uint16 = np.round(
        depth_mm * 100.0
    ).astype(np.uint16)

    png_path = os.path.join(
        output_dir,
        f"{image_name}_depth_mm.png"
    )

    cv2.imwrite(
        png_path,
        depth_uint16
    )

    return npy_path, png_path


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "RGB-only monocular concrete crack-depth "
            "estimation using a modified Depth Anything V2 model."
        )
    )

    parser.add_argument(
        "--input",
        required=True,
        help=(
            "Path to one RGB image or a directory "
            "containing RGB images."
        )
    )

    parser.add_argument(
        "--checkpoint",
        required=True,
        help=(
            "Path to the trained best_mae.pth checkpoint."
        )
    )

    parser.add_argument(
        "--output",
        default="results/example_outputs",
        help=(
            "Directory where predicted depth maps "
            "will be saved."
        )
    )

    parser.add_argument(
        "--input-size",
        type=int,
        default=518,
        help=(
            "Inference tile size. "
            "Default: 518."
        )
    )

    parser.add_argument(
        "--overlap",
        type=int,
        default=128,
        help=(
            "Overlap between neighboring tiles. "
            "Default: 128."
        )
    )

    args = parser.parse_args()

    # --------------------------------------------------------
    # Device
    # --------------------------------------------------------

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        f"Using device: {device}"
    )

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    model = load_model(
        args.checkpoint,
        device
    )

    # --------------------------------------------------------
    # Collect input images
    # --------------------------------------------------------

    input_path = Path(
        args.input
    )

    supported_extensions = {
        ".png",
        ".jpg",
        ".jpeg"
    }

    if input_path.is_file():

        image_paths = [
            input_path
        ]

    elif input_path.is_dir():

        image_paths = sorted(
            [
                path
                for path in input_path.iterdir()
                if path.suffix.lower()
                in supported_extensions
            ]
        )

    else:

        raise FileNotFoundError(
            f"Input path does not exist: "
            f"{input_path}"
        )

    if len(image_paths) == 0:

        raise RuntimeError(
            "No supported RGB images were found."
        )

    print(
        f"Found {len(image_paths)} image(s)."
    )

    # --------------------------------------------------------
    # Inference
    # --------------------------------------------------------

    for image_path in image_paths:

        print(
            f"\nProcessing: "
            f"{image_path.name}"
        )

        image = cv2.imread(
            str(image_path),
            cv2.IMREAD_COLOR
        )

        if image is None:

            print(
                f"WARNING: Could not read "
                f"{image_path}. Skipping."
            )

            continue

        depth_mm = infer_tiled(
            model=model,
            image=image,
            tile_size=args.input_size,
            overlap=args.overlap,
            device=device
        )

        npy_path, png_path = save_depth(
            depth_mm=depth_mm,
            output_dir=args.output,
            image_name=image_path.stem
        )

        print(
            f"Depth range: "
            f"{depth_mm.min():.3f} - "
            f"{depth_mm.max():.3f} mm"
        )

        print(
            f"Saved: {npy_path}"
        )

        print(
            f"Saved: {png_path}"
        )

    print(
        "\nInference completed successfully."
    )


if __name__ == "__main__":
    main()

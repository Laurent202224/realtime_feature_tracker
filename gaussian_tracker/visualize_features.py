"""
Visualize extracted Gaussian feature maps.

Produces:
  - PCA visualization of the 64-channel feature map (RGB image)
  - Per-channel heatmaps for selected channels
  - Saves a summary JSON with metadata
"""

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent


def feature_map_to_pca_rgb(feature_map: torch.Tensor) -> np.ndarray:
    """
    Reduce 64-channel feature map to 3 channels via PCA for visualization.
    Input: (C, H, W) tensor
    Output: (H, W, 3) uint8 numpy array
    """
    C, H, W = feature_map.shape
    # Reshape to (H*W, C)
    pixels = feature_map.float().reshape(C, -1).T.numpy()  # (H*W, C)
    # Center
    mean = pixels.mean(axis=0)
    centered = pixels - mean
    # SVD for top 3 components
    U, S, Vt = np.linalg.svd(centered, full_matrices=False)
    proj = centered @ Vt[:3].T  # (H*W, 3)
    # Normalize to 0-255
    for i in range(3):
        mn, mx = proj[:, i].min(), proj[:, i].max()
        if mx - mn > 1e-6:
            proj[:, i] = (proj[:, i] - mn) / (mx - mn) * 255
        else:
            proj[:, i] = 128
    return proj.reshape(H, W, 3).astype(np.uint8)


def channel_heatmap(feature_map: torch.Tensor, channel: int) -> np.ndarray:
    """Single channel as a colormap heatmap. Returns (H, W, 3) uint8."""
    ch = feature_map[channel].float().numpy()
    mn, mx = ch.min(), ch.max()
    if mx - mn > 1e-6:
        ch = ((ch - mn) / (mx - mn) * 255).astype(np.uint8)
    else:
        ch = np.full_like(ch, 128, dtype=np.uint8)
    return cv2.applyColorMap(ch, cv2.COLORMAP_VIRIDIS)


def main():
    parser = argparse.ArgumentParser(description="Visualize extracted features")
    parser.add_argument(
        "--feature_dir",
        type=str,
        default=str(SCRIPT_DIR.parent / "datasets" / "ellis_island_features"),
    )
    parser.add_argument(
        "--image_dir",
        type=str,
        default=str(
            SCRIPT_DIR.parent
            / "datasets"
            / "images.Ellis_Island"
            / "Ellis_Island"
            / "images"
        ),
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(SCRIPT_DIR.parent / "output" / "feature_vis"),
    )
    parser.add_argument("--num_images", type=int, default=5)
    parser.add_argument(
        "--channels", type=str, default="0,1,2,16,32,63", help="Comma-separated channel indices to visualize"
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    channels = [int(c) for c in args.channels.split(",")]

    feature_files = sorted(Path(args.feature_dir).glob("*.pt"))[: args.num_images]
    print(f"Visualizing {len(feature_files)} feature files")

    for pt_path in feature_files:
        stem = pt_path.stem
        data = torch.load(pt_path, weights_only=False)
        fm = data["feature_map"]  # (64, 256, 256) float16
        orig_size = data["original_size"]

        print(f"\n{stem}: feature_map={fm.shape}, original_size={orig_size}")

        # Save metadata as JSON
        meta = {
            "image_id": stem,
            "feature_map_shape": list(fm.shape),
            "feature_map_dtype": str(fm.dtype),
            "original_size": list(orig_size),
            "feature_map_stats": {
                "min": float(fm.float().min()),
                "max": float(fm.float().max()),
                "mean": float(fm.float().mean()),
                "std": float(fm.float().std()),
            },
            "per_channel_stats": [
                {
                    "channel": int(c),
                    "min": float(fm[c].float().min()),
                    "max": float(fm[c].float().max()),
                    "mean": float(fm[c].float().mean()),
                }
                for c in channels
            ],
        }
        json_path = os.path.join(args.output_dir, f"{stem}_meta.json")
        with open(json_path, "w") as jf:
            json.dump(meta, jf, indent=2)
        print(f"  Saved metadata: {json_path}")

        # PCA RGB visualization
        pca_img = feature_map_to_pca_rgb(fm)
        pca_path = os.path.join(args.output_dir, f"{stem}_pca.png")
        cv2.imwrite(pca_path, cv2.cvtColor(pca_img, cv2.COLOR_RGB2BGR))
        print(f"  Saved PCA vis: {pca_path}")

        # Channel heatmaps
        for ch in channels:
            hm = channel_heatmap(fm, ch)
            hm_path = os.path.join(args.output_dir, f"{stem}_ch{ch:02d}.png")
            cv2.imwrite(hm_path, hm)

        # Load original image for side-by-side comparison
        orig_path = os.path.join(args.image_dir, f"{stem}.jpg")
        if os.path.exists(orig_path):
            orig_img = cv2.imread(orig_path)
            orig_resized = cv2.resize(orig_img, (256, 256))
            pca_bgr = cv2.cvtColor(pca_img, cv2.COLOR_RGB2BGR)
            side_by_side = np.hstack([orig_resized, pca_bgr])
            sbs_path = os.path.join(args.output_dir, f"{stem}_comparison.png")
            cv2.imwrite(sbs_path, side_by_side)
            print(f"  Saved comparison: {sbs_path}")

    print(f"\nAll visualizations saved to {args.output_dir}")


if __name__ == "__main__":
    main()

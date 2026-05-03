"""
Extract Gaussian features from Ellis Island images using Instant-GI's InitNet.

Saves per-image:
  - feature_map: (64, target_size, target_size) — ConvNeXt-UNet encoder output, bilinear-resized
  - xy: (N, 2)        — Gaussian center positions in [-1, 1]
  - scale: (N, 2)     — Gaussian scales
  - rotation: (N, 1)  — Gaussian rotations
  - color: (N, 3)     — Gaussian RGB colors
  - original_size: (H, W) tuple

No rendering is performed — we only run through the encoder + Gaussian head.
"""

import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import torch
import torch.nn.functional as F
from tqdm import tqdm

# Add Instant-GI to path
SCRIPT_DIR = Path(__file__).resolve().parent
INSTANT_GI_DIR = SCRIPT_DIR.parent / "Instant-GI"
sys.path.insert(0, str(INSTANT_GI_DIR))

from generalizable_model.init_net import InitNet
from train import parse_args


def load_model(config_path: str) -> InitNet:
    """Load the pre-trained InitNet model."""
    # parse_args produces relative paths, so we need to resolve from Instant-GI dir
    old_cwd = os.getcwd()
    os.chdir(str(INSTANT_GI_DIR))
    args = parse_args(["--config", config_path])
    model = InitNet(kernel_size=args.model.kernel_size)
    checkpoint = torch.load(args.model.init_model_path, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    os.chdir(old_cwd)
    model = model.cuda().eval()
    return model


def extract_single_image(model: InitNet, image_path: str, target_size: int = 256,
                         feature_map_only: bool = False):
    """
    Extract Gaussian features from a single image.

    If feature_map_only=True, only runs the encoder (~50ms) and skips the
    expensive ellipse processing + Gaussian head (~4s). This is what we need
    for V1 of the matching model.

    Returns a dict with feature_map and optionally xy, scale, rotation, color.
    """
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    H_orig, W_orig = img.shape[:2]

    img_tensor = (
        torch.from_numpy(img).float().permute(2, 0, 1).unsqueeze(0) / 255.0
    ).cuda()

    with torch.no_grad():
        # Step 1: Extract the 64-channel feature map from the encoder
        feature_map = model.feature_net(img_tensor)  # (1, 64, H, W)

        # Step 2: Resize feature map to fixed target size
        feature_map_resized = F.interpolate(
            feature_map, size=(target_size, target_size), mode="bilinear", align_corners=False
        ).squeeze(0)  # (64, target_size, target_size)

    result = {
        "feature_map": feature_map_resized.cpu().half(),  # float16 to save space
        "original_size": (H_orig, W_orig),
    }

    if not feature_map_only:
        with torch.no_grad():
            # Step 3: Run full forward pass to get per-Gaussian properties (no render)
            xy, scale, rotation, color, triangles = model(img_tensor, get_gaussians=True)
        result.update({
            "xy": xy.cpu().half(),
            "scale": scale.cpu().half(),
            "rotation": rotation.cpu().half(),
            "color": color.cpu().half(),
        })

    return result


def main():
    parser = argparse.ArgumentParser(description="Extract Gaussian features from images")
    parser.add_argument(
        "--image_dir",
        type=str,
        default=str(SCRIPT_DIR.parent / "datasets" / "images.Ellis_Island" / "Ellis_Island" / "images"),
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(SCRIPT_DIR.parent / "datasets" / "ellis_island_features"),
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(INSTANT_GI_DIR / "datasets" / "general.yaml"),
    )
    parser.add_argument("--target_size", type=int, default=256)
    parser.add_argument("--num_images", type=int, default=0, help="0 = all images")
    parser.add_argument("--feature_map_only", action="store_true",
                        help="Only extract encoder feature maps (much faster, skips Gaussian params)")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Find all images
    image_dir = Path(args.image_dir)
    image_paths = sorted(
        list(image_dir.glob("*.jpg"))
        + list(image_dir.glob("*.png"))
        + list(image_dir.glob("*.jpeg"))
    )
    if args.num_images > 0:
        image_paths = image_paths[: args.num_images]

    print(f"Found {len(image_paths)} images in {image_dir}")
    print(f"Output directory: {args.output_dir}")
    print(f"Target feature map size: {args.target_size}x{args.target_size}")

    # Load model
    print("Loading Instant-GI model...")
    model = load_model(args.config)
    print("Model loaded.")

    # Warm up GPU
    dummy = torch.randn(1, 3, 256, 256).cuda()
    with torch.no_grad():
        model.feature_net(dummy)
    del dummy
    torch.cuda.empty_cache()

    # Extract features
    times = []
    skipped = 0
    for img_path in tqdm(image_paths, desc="Extracting features"):
        stem = img_path.stem
        out_path = Path(args.output_dir) / f"{stem}.pt"

        if out_path.exists():
            skipped += 1
            continue

        try:
            t0 = time.time()
            features = extract_single_image(model, str(img_path), args.target_size,
                                               feature_map_only=args.feature_map_only)
            t1 = time.time()
            times.append(t1 - t0)

            torch.save(features, out_path)
        except Exception as e:
            print(f"\nError processing {img_path.name}: {e}")
            continue

        # Free CUDA cache periodically
        if len(times) % 50 == 0:
            torch.cuda.empty_cache()

    if skipped:
        print(f"Skipped {skipped} already-extracted images.")
    if times:
        avg_time = sum(times) / len(times)
        print(f"\nExtracted {len(times)} images.")
        print(f"Average time per image: {avg_time:.3f}s ({1/avg_time:.1f} img/s)")


if __name__ == "__main__":
    main()

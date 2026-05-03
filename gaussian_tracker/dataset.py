"""
PyTorch Dataset for Ellis Island image pairs with GT homographies.

Loads pre-extracted feature maps and converts GT homographies to
4-point corner offsets in the 256×256 feature map coordinate space.
"""

import os
import re
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


def scale_homography(H: np.ndarray, src_wh: tuple, dst_wh: tuple,
                     target_size: int = 256) -> np.ndarray:
    """
    Rescale a homography from original image coordinates to target_size×target_size.

    H maps points in image1 (src) to image2 (dst) in original pixel coords.
    We want H' that maps points in the 256×256 feature space.

    H' = S_dst @ H @ S_src^{-1}

    where S scales from target_size to original coords.
    """
    sw, sh = src_wh
    dw, dh = dst_wh

    # S_src: maps from 256×256 → original src coords
    S_src = np.array([
        [sw / target_size, 0, 0],
        [0, sh / target_size, 0],
        [0, 0, 1]
    ], dtype=np.float64)

    # S_dst_inv: maps from original dst coords → 256×256
    S_dst_inv = np.array([
        [target_size / dw, 0, 0],
        [0, target_size / dh, 0],
        [0, 0, 1]
    ], dtype=np.float64)

    return S_dst_inv @ H @ S_src


def homography_to_4pt_offset(H: np.ndarray, size: int = 256) -> np.ndarray:
    """
    Convert a 3×3 homography to 4-point corner offset representation.

    Defines 4 corners of the source image, warps them through H,
    and returns the displacement (8 values).

    Corners: top-left, top-right, bottom-right, bottom-left
    Returns: (8,) array of [dx0, dy0, dx1, dy1, dx2, dy2, dx3, dy3]
    """
    corners = np.array([
        [0, 0],
        [size, 0],
        [size, size],
        [0, size],
    ], dtype=np.float64)

    # Warp corners: p' = H @ p (homogeneous)
    ones = np.ones((4, 1), dtype=np.float64)
    corners_h = np.hstack([corners, ones])  # (4, 3)
    warped_h = (H @ corners_h.T).T  # (4, 3)

    # Dehomogenize
    warped = warped_h[:, :2] / warped_h[:, 2:3]

    # Offset
    offset = (warped - corners).flatten()  # (8,)
    return offset.astype(np.float32)


def offset_to_homography(offset: np.ndarray, size: int = 256) -> np.ndarray:
    """
    Convert 4-point offset back to a 3×3 homography matrix.

    This is the inverse of homography_to_4pt_offset.
    Uses DLT (Direct Linear Transform) to compute H from 4 point correspondences.
    """
    corners = np.array([
        [0, 0],
        [size, 0],
        [size, size],
        [0, size],
    ], dtype=np.float64)

    offset = offset.reshape(4, 2)
    warped = corners + offset

    # Build DLT system: for each correspondence (x,y) -> (x',y')
    A = []
    for i in range(4):
        x, y = corners[i]
        xp, yp = warped[i]
        A.append([-x, -y, -1, 0, 0, 0, x * xp, y * xp, xp])
        A.append([0, 0, 0, -x, -y, -1, x * yp, y * yp, yp])
    A = np.array(A)

    _, _, Vt = np.linalg.svd(A)
    H = Vt[-1].reshape(3, 3)
    H = H / H[2, 2]
    return H


class EllisIslandDataset(Dataset):
    """
    Dataset of Ellis Island image pairs with GT homographies.

    Returns (feature_map_A, feature_map_B, offset_gt) where:
      - feature_map_A: (64, 256, 256) float32
      - feature_map_B: (64, 256, 256) float32
      - offset_gt: (8,) float32 — 4-point corner offsets in 256×256 space
    """

    # Regex: hom_<num>_<hex>_o_<num>_<hex>_o_<conf>
    KEY_PATTERN = re.compile(r'^hom_(\d+_[a-f0-9]+_o)_(\d+_[a-f0-9]+_o)_(\d+)$')

    def __init__(self, data_root: str, split: str = "train", val_ratio: float = 0.2,
                 target_size: int = 256, seed: int = 42):
        self.data_root = Path(data_root)
        self.target_size = target_size
        self.feature_dir = self.data_root / "ellis_island_features"
        h5_path = self.data_root / "Ellis_Island_homographies.h5"

        assert h5_path.exists(), f"H5 file not found: {h5_path}"
        assert self.feature_dir.exists(), f"Feature dir not found: {self.feature_dir}"

        # Parse all pairs from H5
        self.pairs = []  # list of (img1_id, img2_id, hom_key)
        self.homographies = {}  # hom_key -> (3,3) array
        self.sizes = {}  # img_id -> (W, H)

        with h5py.File(h5_path, "r") as f:
            # Load image sizes
            for k in f.keys():
                if k.startswith("size_"):
                    img_id = k[5:]
                    wh = f[k][()].flatten()
                    self.sizes[img_id] = (float(wh[0]), float(wh[1]))

            # Load pairs + homographies
            for k in f.keys():
                if not k.startswith("hom_"):
                    continue
                m = self.KEY_PATTERN.match(k)
                if not m:
                    continue
                img1, img2, conf = m.groups()

                # Check that feature files exist for both images
                if not (self.feature_dir / f"{img1}.pt").exists():
                    continue
                if not (self.feature_dir / f"{img2}.pt").exists():
                    continue

                H = f[k][()].astype(np.float64)
                self.homographies[k] = H
                self.pairs.append((img1, img2, k))

        # Sort for reproducibility, then split
        self.pairs.sort(key=lambda x: x[2])

        rng = np.random.RandomState(seed)
        indices = rng.permutation(len(self.pairs))
        n_val = int(len(self.pairs) * val_ratio)

        if split == "train":
            selected = sorted(indices[n_val:])
        elif split == "val":
            selected = sorted(indices[:n_val])
        else:
            selected = list(range(len(self.pairs)))

        self.pairs = [self.pairs[i] for i in selected]

        # Cache for loaded feature maps (479 unique images × 8 MB = ~3.8 GB)
        self._feature_cache = {}

    def _load_feature(self, img_id: str) -> torch.Tensor:
        if img_id not in self._feature_cache:
            path = self.feature_dir / f"{img_id}.pt"
            data = torch.load(path, weights_only=False)
            self._feature_cache[img_id] = data["feature_map"].float()  # (64, 256, 256)
        return self._feature_cache[img_id]

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img1_id, img2_id, hom_key = self.pairs[idx]

        feat_A = self._load_feature(img1_id)  # (64, 256, 256)
        feat_B = self._load_feature(img2_id)  # (64, 256, 256)

        H = self.homographies[hom_key]

        # Scale homography to 256×256 space
        src_wh = self.sizes[img1_id]
        dst_wh = self.sizes[img2_id]
        H_scaled = scale_homography(H, src_wh, dst_wh, self.target_size)

        # Convert to 4-point offset
        offset = homography_to_4pt_offset(H_scaled, self.target_size)

        return feat_A, feat_B, torch.from_numpy(offset)

"""
HomographyNet: CNN that predicts 4-point homography offsets from
stacked Gaussian feature maps.

Input:  (B, 128, 256, 256) — concat of feature_map_A and feature_map_B
Output: (B, 8) — 4-point corner offsets [dx0,dy0, dx1,dy1, dx2,dy2, dx3,dy3]
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """Conv2d + BatchNorm + ReLU + MaxPool."""

    def __init__(self, in_ch, out_ch, kernel_size=3, pool=True):
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, out_ch, kernel_size, padding=kernel_size // 2),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if pool:
            layers.append(nn.MaxPool2d(2))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class ResBlock(nn.Module):
    """Residual block with two conv layers."""

    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        residual = x
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        return F.relu(out + residual, inplace=True)


class HomographyNet(nn.Module):
    """
    Improved HomographyNet with deeper architecture and residual blocks.

    Takes concatenated feature maps from two images and regresses
    the 4-point homography offset (8 values).
    """

    def __init__(self, in_channels=128):
        super().__init__()

        # Downsample from 256→8 with increasing channels + residual refinement
        self.features = nn.Sequential(
            ConvBlock(in_channels, 64),   # → (64, 128, 128)
            ConvBlock(64, 128),           # → (128, 64, 64)
            ResBlock(128),
            ConvBlock(128, 256),          # → (256, 32, 32)
            ResBlock(256),
            ConvBlock(256, 256),          # → (256, 16, 16)
            ResBlock(256),
            ConvBlock(256, 256),          # → (256, 8, 8)
        )

        self.pool = nn.AdaptiveAvgPool2d(1)

        self.regressor = nn.Sequential(
            nn.Linear(256, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, 8),
        )

    def forward(self, x):
        """
        Args:
            x: (B, 128, 256, 256) — stacked feature maps from image pair
        Returns:
            (B, 8) — predicted 4-point corner offsets
        """
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.regressor(x)

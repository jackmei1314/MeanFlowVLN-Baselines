"""Coarse-to-fine goal refiner for RemoteUAV HETT.

The HETT ET head predicts a *coarse* normalized goal from the 240x240 global
navigation map.  That global map covers 800-1600 m in RemoteUAV, so the coarse
goal error is large.  This module refines the coarse goal using a high-resolution
crop of the original orthophoto around a candidate centre.

Inputs
------
images : (N, 3, S, S) float tensor, RGB normalised with the Darknet mean/std used
         by the agent (the caller does the normalisation).
coords : (N, 2) float tensor, normalised candidate centre in the map:
         (x / width_m, (height_m - y) / height_m), the same convention as the env.

Outputs
-------
offset : (N, 2) in [-0.5, 0.5], multiplied by the crop side (metres) to obtain a
         residual from the candidate centre to the refined goal.
score  : (N,) logits; trained with BCE (1 = crop contains the true goal centre).
"""
from __future__ import annotations

import torch
import torch.nn as nn


class GoalRefiner(nn.Module):
    def __init__(self, in_channels: int = 3, crop_size: int = 224):
        super().__init__()
        self.crop_size = int(crop_size)
        self.trunk = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, stride=2, padding=1),
            nn.GroupNorm(8, 32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.GroupNorm(8, 128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, stride=2, padding=1),
            nn.GroupNorm(8, 128),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d((4, 4))
        self.coord_fc = nn.Sequential(nn.Linear(2, 32), nn.ReLU(inplace=True))
        self.fc = nn.Sequential(
            nn.Linear(128 * 4 * 4 + 32, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
        )
        self.offset_head = nn.Linear(256, 2)
        self.score_head = nn.Linear(256, 1)
        # Start as a near-no-op: zero residual, score 0.
        nn.init.zeros_(self.offset_head.weight)
        nn.init.zeros_(self.offset_head.bias)
        nn.init.zeros_(self.score_head.weight)
        nn.init.zeros_(self.score_head.bias)

    def forward(self, images: torch.Tensor, coords: torch.Tensor):
        feat = self.trunk(images)
        feat = self.pool(feat).flatten(1)
        c = self.coord_fc(coords)
        h = self.fc(torch.cat([feat, c], dim=1))
        offset = torch.tanh(self.offset_head(h)) * 0.5
        score = self.score_head(h).squeeze(-1)
        return offset, score

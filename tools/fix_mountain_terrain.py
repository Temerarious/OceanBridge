"""Route accidental bright white-sand weight remainder (255 - ch0 - ch1 - ch2) on
high-altitude inland mountain terrain tiles into natural mountain rock (ch2).

Prevents bright coastal-sand patches from appearing on steep inland mountainsides
(reservoir cliffs, hillside ridges) without altering geometry, collision, or slot counts.
"""
from __future__ import annotations

import numpy as np


def fix_high_altitude_weights(
    weights: np.ndarray,
    heights: np.ndarray,
    min_elevation_m: float = 25.0,
    steep_elevation_m: float | None = None,
    steep_slope_threshold: float = 0.35,
    cell_size_m: float = 1.0,
) -> np.ndarray:
    """Return a copy of RGBA terrain weights with ch3 remainder routed into ch2
    above min_elevation_m, and optionally on steep coastal bluffs above steep_elevation_m."""
    out = np.array(weights, copy=True)
    s012 = (
        out[..., 0].astype(np.int32)
        + out[..., 1].astype(np.int32)
        + out[..., 2].astype(np.int32)
    )
    rem = np.clip(255 - s012, 0, 255)
    high = heights > min_elevation_m
    if steep_elevation_m is not None and heights.ndim >= 2 and min(heights.shape[:2]) >= 2 and cell_size_m > 0.0:
        gy, gx = np.gradient(heights.astype(np.float32), cell_size_m)
        slope = np.hypot(gx, gy)
        high = high | ((heights > steep_elevation_m) & (slope > steep_slope_threshold))
    out[..., 2] = np.where(
        high,
        np.clip(out[..., 2].astype(np.int32) + rem, 0, 255),
        out[..., 2],
    ).astype(np.uint8)
    return np.ascontiguousarray(out)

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
) -> np.ndarray:
    """Return a copy of RGBA terrain weights with ch3 remainder routed into ch2 above min_elevation_m."""
    out = np.array(weights, copy=True)
    s012 = (
        out[..., 0].astype(np.int32)
        + out[..., 1].astype(np.int32)
        + out[..., 2].astype(np.int32)
    )
    rem = np.clip(255 - s012, 0, 255)
    high = heights > min_elevation_m
    out[..., 2] = np.where(
        high,
        np.clip(out[..., 2].astype(np.int32) + rem, 0, 255),
        out[..., 2],
    ).astype(np.uint8)
    return np.ascontiguousarray(out)

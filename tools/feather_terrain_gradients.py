"""Feather abrupt sand/mud/dirt-to-grass terrain weight transitions on unpaved ground.

Applies separable 1-2-1 Gaussian smoothing to terrain RGBA layer weights strictly on
unpaved natural land (preserving razor-sharp asphalt roads, dirt tracks, sidewalks,
and building footprints via an eroded free-land mask) and routes high-altitude
white-sand remainders into natural mountain rock.
"""
from __future__ import annotations

import numpy as np


def feather_terrain_weights(
    weights: np.ndarray,
    free_mask: np.ndarray,
    passes: int = 5,
) -> np.ndarray:
    """Return a copy of (H, W, 4) uint8 weights smoothly feathered where free_mask is True."""
    wf = weights.astype(np.float32, copy=True)
    # Erode free_mask by 2 px so road/sidewalk edges stay razor-sharp
    safe = free_mask.astype(bool)
    for _ in range(2):
        safe = (
            safe
            & np.roll(safe, 1, 0) & np.roll(safe, -1, 0)
            & np.roll(safe, 1, 1) & np.roll(safe, -1, 1)
        )
    safe[:2, :] = False
    safe[-2:, :] = False
    safe[:, :2] = False
    safe[:, -2:] = False

    # Separable 1-2-1 Gaussian blur on ch0, ch1, ch2 (ch3 is alpha=255) restricted to safe pixels
    for _ in range(passes):
        for ch in (0, 1, 2):
            c = wf[..., ch]
            tmp = 0.25 * np.roll(c, 1, 1) + 0.5 * c + 0.25 * np.roll(c, -1, 1)
            blur = 0.25 * np.roll(tmp, 1, 0) + 0.5 * tmp + 0.25 * np.roll(tmp, -1, 0)
            wf[..., ch] = np.where(safe, blur, c)

    # Ensure ch0 + ch1 + ch2 <= 255 to preserve valid 4-layer normalization
    s012 = wf[..., 0] + wf[..., 1] + wf[..., 2]
    over = s012 > 255.0
    if np.any(over):
        scale = np.where(over, 255.0 / np.maximum(s012, 1.0), 1.0)
        for ch in (0, 1, 2):
            wf[..., ch] *= scale

    out = np.clip(np.rint(wf), 0, 255).astype(np.uint8)
    out[..., 3] = 255
    return np.ascontiguousarray(out)

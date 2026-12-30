"""Smooth uneven heightfield bumps and spikes on paved roads and sidewalks without
lowering texture quality or altering steep natural cliffs or building foundations.

Targets only local Laplacian spikes (|z - avg4(z)| > bump_thresh_m) on paved road/sidewalk
pixels (kind in {1, 2}) whose neighborhood slope is moderate (< max_slope), applying
iterative local smoothing strictly to the spike pixels so curbs, slopes, and natural
terrain remain crisp while raised sidewalk/road bumps vanish.
"""
from __future__ import annotations

import numpy as np


def smooth_road_and_sidewalk_bumps(
    z: np.ndarray,
    kind: np.ndarray,
    passes: int = 4,
    bump_thresh_m: float = 0.14,
    max_slope: float = 0.55,
) -> tuple[np.ndarray, dict]:
    """Return (smoothed_z, stats) removing local Laplacian bumps on paved roads & sidewalks."""
    zf = np.array(z, dtype=np.float32, copy=True)
    paved = (kind == 1) | (kind == 2)
    gy, gx = np.gradient(zf)
    slope = np.hypot(gx, gy)
    eligible = paved & (slope < max_slope)
    eligible[:2, :] = False
    eligible[-2:, :] = False
    eligible[:, :2] = False
    eligible[:, -2:] = False

    def _lap(arr: np.ndarray) -> np.ndarray:
        avg4 = 0.25 * (
            np.roll(arr, 1, 0) + np.roll(arr, -1, 0) + np.roll(arr, 1, 1) + np.roll(arr, -1, 1)
        )
        return np.abs(arr - avg4)

    before_bumps = int((eligible & (_lap(zf) > bump_thresh_m)).sum())
    total_touched = np.zeros_like(eligible)

    for _ in range(passes):
        avg4 = 0.25 * (
            np.roll(zf, 1, 0) + np.roll(zf, -1, 0) + np.roll(zf, 1, 1) + np.roll(zf, -1, 1)
        )
        is_bump = eligible & (np.abs(zf - avg4) > bump_thresh_m)
        # Also gently feather immediate 1m neighbors of a bump so no step lip remains
        halo = is_bump | (
            eligible
            & (
                np.roll(is_bump, 1, 0)
                | np.roll(is_bump, -1, 0)
                | np.roll(is_bump, 1, 1)
                | np.roll(is_bump, -1, 1)
            )
        )
        total_touched |= halo
        zf = np.where(halo, 0.5 * zf + 0.5 * avg4, zf)

    after_bumps = int((eligible & (_lap(zf) > bump_thresh_m)).sum())
    stats = {
        "eligible_paved_px": int(eligible.sum()),
        "touched_px": int(total_touched.sum()),
        "before_bumps": before_bumps,
        "after_bumps": after_bumps,
    }
    return zf, stats

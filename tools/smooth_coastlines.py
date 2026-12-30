"""Naturalize blocky or jagged squared coastline edges on add-on island heightfields.

Applies iterative separable Gaussian bevel smoothing strictly to natural coastal
transition pixels (z in [-12, +14] m near the shoreline, excluding paved/concrete
docks, piers, and seawalls where kind in {1, 2}) so 1-pixel vertical drops and
grid-aligned blocky notches become organic, gently sloped natural shorelines.
"""
from __future__ import annotations

import numpy as np


def smooth_coastal_heightfield(
    z: np.ndarray,
    kind: np.ndarray,
    passes: int = 10,
    z_min: float = -16.0,
    z_max: float = 14.0,
    slope_thresh: float = 0.75,
    preserve_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """Return (smoothed_z, stats) preserving docks/seawalls (preserve_mask or kind 1 & 2) and inland terrain."""
    zf = np.array(z, dtype=np.float32, copy=True)
    h, w = zf.shape
    paved = preserve_mask.astype(bool) if preserve_mask is not None else ((kind == 1) | (kind == 2))

    # Dilate paved mask by 3 m so concrete quays, docks, and coastal roads never round off
    paved_pad = paved.copy()
    for dy in (-3, -2, -1, 0, 1, 2, 3):
        for dx in (-3, -2, -1, 0, 1, 2, 3):
            if dx * dx + dy * dy <= 9:
                paved_pad |= np.roll(np.roll(paved, dy, 0), dx, 1)

    # Locate the shoreline band (pixels within ~10 m of z=0 crossing) + any steep coastal drop
    sea = zf <= 0.2
    land = ~sea
    shore_edge = (
        (sea & (np.roll(land, 1, 0) | np.roll(land, -1, 0) | np.roll(land, 1, 1) | np.roll(land, -1, 1)))
        | (land & (np.roll(sea, 1, 0) | np.roll(sea, -1, 0) | np.roll(sea, 1, 1) | np.roll(sea, -1, 1)))
    )
    # Expand shoreline edge by 10 m using separable box dilation
    band = shore_edge.copy()
    for _ in range(10):
        band |= np.roll(band, 1, 0) | np.roll(band, -1, 0) | np.roll(band, 1, 1) | np.roll(band, -1, 1)

    gy, gx = np.gradient(zf)
    sl = np.hypot(gx, gy)
    steep_coast = (zf >= z_min) & (zf <= z_max) & (sl > slope_thresh)
    for _ in range(4):
        steep_coast |= (
            np.roll(steep_coast, 1, 0)
            | np.roll(steep_coast, -1, 0)
            | np.roll(steep_coast, 1, 1)
            | np.roll(steep_coast, -1, 1)
        )

    # Soft blend mask: 1.0 on natural jagged/shoreline coastal band, 0.0 on paved docks or inland
    active = (band | steep_coast) & (zf >= z_min - 4.0) & (zf <= z_max + 4.0) & (~paved_pad)
    # Zero borders so roll never wraps across map edges
    active[:2, :] = False
    active[-2:, :] = False
    active[:, :2] = False
    active[:, -2:] = False

    def _count_drops(arr: np.ndarray) -> int:
        drops = (arr > 0.5) & (
            (np.roll(arr, 1, 0) <= -8.0) | (np.roll(arr, -1, 0) <= -8.0)
            | (np.roll(arr, 1, 1) <= -8.0) | (np.roll(arr, -1, 1) <= -8.0)
        ) & (~paved_pad)
        return int(drops[2:-2, 2:-2].sum())

    before_jumps = _count_drops(zf)

    # Separable 1-2-1 Gaussian smoothing restricted to `active` pixels
    for _ in range(passes):
        tmp = 0.25 * np.roll(zf, 1, 1) + 0.5 * zf + 0.25 * np.roll(zf, -1, 1)
        blurred = 0.25 * np.roll(tmp, 1, 0) + 0.5 * tmp + 0.25 * np.roll(tmp, -1, 0)
        zf = np.where(active, blurred, zf)

    after_jumps = _count_drops(zf)

    gy2, gx2 = np.gradient(zf)
    sl2 = np.hypot(gx2, gy2)
    stats = {
        "active_px": int(active.sum()),
        "before_vertical_drops": before_jumps,
        "after_vertical_drops": after_jumps,
        "before_steep_px": int(((z >= z_min) & (z <= z_max) & (sl > 2.0) & (~paved_pad)).sum()),
        "after_steep_px": int(((zf >= z_min) & (zf <= z_max) & (sl2 > 2.0) & (~paved_pad)).sum()),
    }
    return zf, stats

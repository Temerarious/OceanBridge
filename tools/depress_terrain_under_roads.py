"""Prevent terrain heightfield meshes from poking through paved road ribbons, bridges,
and highway tunnel portals without lowering texture quality or altering off-road terrain.

For every paved road segment in the road graph, gently clamps the underlying heightfield
to at most (z_road - clearance_m) across the road corridor (feathered smoothly to 0 m at
the shoulder), eliminating road-surface Z-fighting and buried lane markings across bridges,
freeways, and tunnel portals.
"""
from __future__ import annotations

import numpy as np


def depress_terrain_under_road_segments(
    z: np.ndarray,
    kind: np.ndarray,
    x0: int,
    y0: int,
    segments: np.ndarray,
    clearance_m: float = 0.24,
    half_width_m: int = 5,
    max_depress_m: float = 1.6,
) -> tuple[np.ndarray, dict]:
    """Clamp heightfield `z` below paved road segments (N, 2, 3) in world (x, y, z).

    Only depresses pixels where `z` is currently above `z_road - clearance_m` AND within
    `max_depress_m` of the road surface (so deep underground tunnels are handled safely
    without carving cliffside trenches, while road Z-fighting & buried roads are eliminated).
    """
    zf = np.array(z, dtype=np.float32, copy=True)
    h, w = zf.shape
    road_cap = np.full((h, w), np.inf, dtype=np.float32)

    # Rasterize each road segment onto 1 m grid at 1 m step intervals
    for seg in segments:
        p0, p1 = seg[0], seg[1]
        dist = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
        steps = max(1, int(np.ceil(dist)))
        ts = np.linspace(0.0, 1.0, steps + 1, dtype=np.float32)
        xs = np.rint(p0[0] + (p1[0] - p0[0]) * ts).astype(np.int32) - x0
        ys = np.rint(p0[1] + (p1[1] - p0[1]) * ts).astype(np.int32) - y0
        zs = (p0[2] + (p1[2] - p0[2]) * ts).astype(np.float32) - clearance_m
        valid = (xs >= half_width_m) & (xs < w - half_width_m) & (ys >= half_width_m) & (ys < h - half_width_m)
        if not np.any(valid):
            continue
        xs, ys, zs = xs[valid], ys[valid], zs[valid]
        for dy in range(-half_width_m, half_width_m + 1):
            for dx in range(-half_width_m, half_width_m + 1):
                r2 = dx * dx + dy * dy
                if r2 > half_width_m * half_width_m:
                    continue
                # Feather clearance gently near the outer shoulder
                r = float(np.sqrt(r2))
                feather = 0.0 if r <= half_width_m - 2 else (r - (half_width_m - 2)) * 0.10
                np.minimum.at(road_cap, (ys + dy, xs + dx), zs + feather)

    has_cap = np.isfinite(road_cap)
    # Only clamp where terrain is poking above the road cap by up to max_depress_m
    # (or on paved kind==1 pixels where terrain is burying the road)
    diff = zf - road_cap
    apply_mask = has_cap & (diff > 0.02) & ((diff <= max_depress_m) | ((kind == 1) & (diff <= 3.5)))
    zf = np.where(apply_mask, road_cap, zf)

    stats = {
        "road_corridor_px": int(has_cap.sum()),
        "depressed_px": int(apply_mask.sum()),
        "max_drop_m": float(diff[apply_mask].max()) if np.any(apply_mask) else 0.0,
    }
    return zf, stats

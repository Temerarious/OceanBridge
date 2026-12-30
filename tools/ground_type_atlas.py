"""Generate a documented, labeled 1-meter ground-type classification and boundary atlas
for both add-on islands.

Every 1 m cell is classified into one of 10 explicit ground types with documented
boundaries, area statistics (sq km), and native RAGE9 material/foliage assignments:
  0 = Open Ocean
  1 = Calm Inland / Coastal Water (Lakes, Rivers, Canals, Harbors)
  2 = Asphalt Road & Highway (zero grass, crisp markings, matte RAGE9 PBR)
  3 = Concrete Sidewalk, Plaza & Dock (zero grass, level surface, RAGE9 concrete)
  4 = Lush Grass & Meadow (dense 1.4 m 3D RAGE9 grass carpet + feathered edge)
  5 = Forest Floor & Woodland (dense canopy + ferns + leaf-litter RAGE9 layer)
  6 = Mud, Marsh & Wetland (feathered mud/moss RAGE9 layer + marsh reeds)
  7 = Dirt, Desert & Trail (arid/dirt RAGE9 layer + desert scrub)
  8 = Coastal Beach Sand (feathered golden sand RAGE9 layer + smoothed coast)
  9 = Rock, Cliff & Boulder (100% native RAGE9 rock/stone/blocks PBR)
"""
from __future__ import annotations

import json
import os
import sys
import time
import numpy as np

GROUND_CLASSES = {
    0: {"name": "Open Ocean", "rgb": (16, 44, 84), "grass": False, "rage9_surface": "ocean_deep"},
    1: {"name": "Calm Inland/Harbor Water", "rgb": (42, 138, 168), "grass": False, "rage9_surface": "ocean_wave_control:LAKE"},
    2: {"name": "Asphalt Road/Highway", "rgb": (64, 64, 68), "grass": False, "rage9_surface": "asphalt_matte_pbr_keep_markings"},
    3: {"name": "Concrete Sidewalk/Dock", "rgb": (158, 158, 162), "grass": False, "rage9_surface": "concrete_pbr_level"},
    4: {"name": "Lush Grass/Meadow", "rgb": (78, 152, 58), "grass": True, "rage9_surface": "rage9_grass_layer0_plus_1.4m_3d_carpet"},
    5: {"name": "Forest Floor/Woodland", "rgb": (36, 98, 44), "grass": True, "rage9_surface": "rage9_leaves_layer2_plus_trees_ferns"},
    6: {"name": "Mud/Marsh/Wetland", "rgb": (112, 92, 62), "grass": True, "rage9_surface": "rage9_moss_mud_layer1_feathered"},
    7: {"name": "Dirt/Desert/Trail", "rgb": (184, 152, 102), "grass": True, "rage9_surface": "rage9_soil_desert_plus_scrub"},
    8: {"name": "Coastal Beach Sand", "rgb": (228, 206, 148), "grass": False, "rage9_surface": "rage9_golden_sand_layer3_feathered"},
    9: {"name": "Rock/Cliff/Boulder", "rgb": (126, 118, 112), "grass": False, "rage9_surface": "rage9_rock_gravel_blocks_pbr"},
}


def classify_island_ground(
    z: np.ndarray,
    kind: np.ndarray,
    x0: int,
    y0: int,
    free_mask_1m: np.ndarray | None = None,
    desert_box: tuple[int, int, int, int] | None = None,
) -> tuple[np.ndarray, dict]:
    """Classify every 1 m cell of an island heightfield into GROUND_CLASSES (uint8)."""
    h, w = z.shape
    cls = np.zeros((h, w), dtype=np.uint8)
    gy, gx = np.gradient(z.astype(np.float32))
    slope = np.hypot(gx, gy)

    # 0 = Open ocean, 1 = Calm water within 160m of land or z > -8m
    land = z > 0.3
    cls[(~land) & (z > -8.0)] = 1

    # Paved roads (kind==1) & concrete sidewalks/docks (kind==2)
    cls[land & (kind == 1)] = 2
    cls[land & (kind == 2)] = 3
    if free_mask_1m is not None:
        # Unpaved dirt roads / urban plazas marked non-free in free2
        non_free_land = land & (~free_mask_1m) & (cls == 0)
        cls[non_free_land] = 3

    # Remaining natural unpaved land
    nat = land & (cls == 0)

    # 9 = Steep rocky cliffs & high-altitude rock (slope > 0.65)
    rock = nat & (slope > 0.65)
    cls[rock] = 9
    nat = nat & (~rock)

    # 8 = Coastal beach sand (z < 3.5m or sand kind near shore)
    beach = nat & ((z < 3.5) | ((kind == 3) & (z < 6.0)))
    cls[beach] = 8
    nat = nat & (~beach)

    # 7 = Desert / arid dirt
    if desert_box is not None:
        dx0, dy0, dx1, dy1 = desert_box
        xs = x0 + np.arange(w)[None, :]
        ys = y0 + np.arange(h)[:, None]
        in_des = (xs >= dx0) & (xs <= dx1) & (ys >= dy0) & (ys <= dy1)
        des = nat & in_des
        cls[des] = 7
        nat = nat & (~des)

    # 6 = Mud / wetland / low-elevation marsh (3.5m <= z < 7.0m on kind==3 or flat low ground)
    mud = nat & (z < 7.0) & (slope < 0.12)
    cls[mud] = 6
    nat = nat & (~mud)

    # 5 = Forest floor / woodland slopes (slope 0.22..0.65 on green terrain)
    forest = nat & (kind == 0) & (slope >= 0.22)
    cls[forest] = 5
    nat = nat & (~forest)

    # 7 = Inland dirt / dry scrub (kind == 3 above 6m)
    dirt = nat & (kind == 3)
    cls[dirt] = 7
    nat = nat & (~dirt)

    # 4 = Lush grass & meadow (all remaining natural green land)
    cls[nat] = 4

    # Compute area statistics (each 1m pixel = 1 sq m = 1e-6 sq km)
    vals, cnts = np.unique(cls, return_counts=True)
    counts = {int(v): int(c) for v, c in zip(vals, cnts)}
    summary = {}
    for cid, meta in GROUND_CLASSES.items():
        px = counts.get(cid, 0)
        summary[meta["name"]] = {
            "id": cid,
            "sq_m": px,
            "sq_km": round(px / 1e6, 4),
            "grass_allowed": meta["grass"],
            "rage9_surface": meta["rage9_surface"],
        }
    return cls, summary


def render_atlas_preview(cls: np.ndarray, out_png: str, max_side: int = 1600) -> None:
    """Render a color-coded labeled ground-type boundary preview PNG."""
    from PIL import Image

    h, w = cls.shape
    step = max(1, max(h, w) // max_side)
    sub = cls[::step, ::step]
    # Flip vertically so North (+Y) is at the top of the image
    sub = sub[::-1, :]
    pal = np.zeros((16, 3), dtype=np.uint8)
    for cid, meta in GROUND_CLASSES.items():
        pal[cid] = meta["rgb"]
    rgb = pal[sub]
    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    Image.fromarray(rgb, mode="RGB").save(out_png)


def main() -> None:
    if len(sys.argv) < 5:
        print("Usage: ground_type_atlas.py <island_name> <land.npz> <out_dir> <free2.npy|none> [dx0 dy0 dx1 dy1]")
        sys.exit(2)
    t0 = time.time()
    name, npz_path, out_dir, free2_path = sys.argv[1:5]
    desert_box = tuple(int(v) for v in sys.argv[5:9]) if len(sys.argv) >= 9 else None
    os.makedirs(out_dir, exist_ok=True)

    q = np.load(npz_path)
    z = q["z"].astype(np.float32)
    k = q["kind"].astype(np.uint8)
    x0, y0 = int(q["x0"]), int(q["y0"])
    free1 = None
    if free2_path.lower() != "none" and os.path.exists(free2_path):
        f2 = np.load(free2_path)
        # free2 has origin (-14474, 5274) at 2m/px
        h, w = z.shape
        wy = y0 + np.arange(h)[:, None]
        wx = x0 + np.arange(w)[None, :]
        r = np.clip((wy - 5274) // 2, 0, f2.shape[0] - 1)
        c = np.clip((wx - (-14474)) // 2, 0, f2.shape[1] - 1)
        free1 = f2[r, c]

    cls, summary = classify_island_ground(z, k, x0, y0, free1, desert_box)
    np.savez_compressed(os.path.join(out_dir, f"{name}_ground_atlas.npz"), cls=cls, x0=x0, y0=y0)
    png_path = os.path.join(out_dir, f"{name}_ground_atlas.png")
    render_atlas_preview(cls, png_path)
    manifest = {
        "island": name,
        "origin_m": [x0, y0],
        "size_m": [int(z.shape[1]), int(z.shape[0])],
        "resolution_m": 1.0,
        "classes": summary,
        "elapsed_s": round(time.time() - t0, 2),
    }
    json_path = os.path.join(out_dir, f"{name}_ground_atlas.json")
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    print(f"[{manifest['elapsed_s']}s] Generated {name} 1m ground-type boundary atlas -> {json_path}", flush=True)


if __name__ == "__main__":
    main()

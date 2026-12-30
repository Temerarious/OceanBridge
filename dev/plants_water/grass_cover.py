"""Generates biome-matched procedural grass, wildflower, and desert scrub cover tiles.

Uses the already-built cut-out low-foliage models in plantcut.json (zero additional
drawable slots) and writes 254 m distance-streamed tiles to <out_folder>.

Usage: grass_cover.py <out_folder>
Requires OB_WORK_DIR environment variable pointing to the plants/water work directory.
"""
import glob
import json
import math
import os
import sys
import time

import numpy as np

WORK = os.environ["OB_WORK_DIR"]
OUT = sys.argv[1]
t0 = time.time()

os.chdir(WORK)
land_path = sys.argv[2] if len(sys.argv) > 2 else os.path.join(WORK, "rest", "land_all.npz")
L = np.load(land_path)
A = L["z"].astype(np.float32)
X0, Y0 = int(L["x0"]), int(L["y0"])
H_IMG, W_IMG = A.shape

soil = np.load("soil.npy")
mask = np.load("mask.npy").copy()
W = np.load("watergrid.npy")
S = A.copy()

# Match desert terrain surface if present
DB = (-10874, 11434, -8314, 12970)
land_ov = os.path.join(WORK, "gnd", "land_test2.npz")
if os.path.isfile(land_ov) and os.path.isfile("desert_drawn.npz"):
    w = (slice(DB[1] - Y0, DB[3] - Y0), slice(DB[0] - X0, DB[2] - X0))
    N = np.load(land_ov)["z"][w]
    d = np.load("desert_drawn.npz")
    a = A[w]
    real = (N < a - 0.1) & (d["top"] > N + 0.1)
    S[w] = np.where(real, a, N)
    r = d["r"]
    mask[w] |= (r & 1) | (r & 2) | (r & 8)

# Dilate road/pavement/building mask by 2 m so grass never clips into curbs or walls
blocked = mask > 0
padded = blocked.copy()
for dy in (-2, -1, 0, 1, 2):
    for dx in (-2, -1, 0, 1, 2):
        if dx * dx + dy * dy <= 5:
            padded |= np.roll(np.roll(blocked, dy, 0), dx, 1)

# Map model short name -> (hash, low) from plantcut.json
pc_raw = json.load(open("plantcut.json"))
MODELS = {v["name"]: (v["hash"], float(v["low"])) for v in pc_raw.values()}

BIOME_PALETTES = {
    "desert": [
        "lsv_grass_small_scrub_dry_01",
        "lsv_grass_drymix_med_01",
        "lsv_grass_dry_lrg_01",
        "lsv_weed_drymix_01",
        "lsv_weed_dry_01",
        "lsv_bush_low_dry_sml_01",
    ],
    "hills": [
        "lsv_grass_wildgrass_med_01",
        "lsv_grass_med_01",
        "lsv_grass_tall_dry_01",
        "lsv_weed_greenmix_01",
        "lsv_weed_drymix_01",
        "lsv_flw_wildflower_01",
    ],
    "forest": [
        "lsv_grass_lrg_01",
        "lsv_grass_tall_01",
        "lsv_weed_greenmix_tall_01",
        "lsv_weed_clover_mix_thick_01",
        "lsv_weed_green_sml_01",
        "lsv_flw_daisy_01",
    ],
    "farm": [
        "lsv_grass_med_01",
        "lsv_grass_lrg_01",
        "lsv_weed_clover_03",
        "lsv_weed_greenmix_01",
        "lsv_flw_wildflower_01",
    ],
    "shore": [
        "lsv_bush_dune_sunflower_low_01",
        "lsv_grass_drymix_med_01",
        "lsv_grass_tall_thin_dry_01",
        "lsv_grass_small_scrub_dry_01",
    ],
    "city": [
        "lsv_grass_med_01",
        "lsv_weed_clover_03",
        "lsv_weed_green_sml_01",
        "lsv_flw_daisy_01",
    ],
}

# Filter palettes to models actually present in plantcut.json
for b in list(BIOME_PALETTES):
    BIOME_PALETTES[b] = [m for m in BIOME_PALETTES[b] if m in MODELS]

GRASS_SOILS = {46, 47, 48}
DIRT_SOILS = {31, 32, 35, 36}
SAND_SOILS = {18, 19, 21, 23}
VALID_SOILS = GRASS_SOILS | DIRT_SOILS | SAND_SOILS


def classify_biome(x: float, y: float, z: float, s: int) -> str:
    gx, gy = x + 10850.0, y - 9090.0
    if z < 5.0 and s in SAND_SOILS:
        return "shore"
    if 1550.0 < gx < 2950.0 and 4250.0 < gy < 5350.0 and z < 90.0:
        return "farm"
    if -24.0 <= gx <= 2960.0 and 2300.0 < gy < 4260.0:
        return "desert"
    if gy >= 4260.0 or (gx < -900.0 and gy > 3000.0):
        return "forest"
    if gy > 560.0:
        return "hills"
    return "city"


def clump_field(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Smooth organic clumping field in [0, 1] so tufts form natural patches."""
    a = np.sin(x * 0.043 + np.sin(y * 0.029) * 1.4) * np.cos(y * 0.037 - np.cos(x * 0.031) * 1.2)
    b = np.sin(x * 0.13 - y * 0.11) * 0.35
    return np.clip(0.5 + 0.42 * a + 0.25 * b, 0.0, 1.0)


# Sample on a jittered 4 m grid for lush, natural ground cover within 55-64 m radius
STEP = 4
rng = np.random.default_rng(424242)
ys = np.arange(4, H_IMG - 4, STEP)
xs = np.arange(4, W_IMG - 4, STEP)
gx, gy = np.meshgrid(xs, ys)
gx = gx.ravel()
gy = gy.ravel()

# Apply deterministic sub-cell jitter
jx = rng.uniform(-1.6, 1.6, size=gx.size)
jy = rng.uniform(-1.6, 1.6, size=gy.size)
fx = gx.astype(np.float64) + jx
fy = gy.astype(np.float64) + jy
ix = np.clip(np.floor(fx).astype(np.int32), 2, W_IMG - 3)
iy = np.clip(np.floor(fy).astype(np.int32), 2, H_IMG - 3)

# Fast vectorized pre-filter
s_id = soil[iy, ix]
z_val = S[iy, ix]
w_val = W[iy, ix]
dzx = (S[iy, ix + 1] - S[iy, ix - 1]) * 0.5
dzy = (S[iy + 1, ix] - S[iy - 1, ix]) * 0.5
slope = np.hypot(dzx, dzy)

valid_soil = np.isin(s_id, list(VALID_SOILS))
ok = (~padded[iy, ix]) & valid_soil & (z_val >= 0.8) & (w_val < z_val - 0.15) & (slope <= 0.62)

# Organic density thinning: lush on grass soils, moderate on dirt/desert scrub
wx = fx[ok] + X0
wy = fy[ok] + Y0
wz = z_val[ok]
ws = s_id[ok]
clump = clump_field(wx, wy)
is_grass_soil = np.isin(ws, list(GRASS_SOILS))
prob = np.where(is_grass_soil, 0.34 + 0.54 * clump, 0.12 + 0.28 * clump)
keep_mask = rng.random(wx.size) < prob

wx, wy, wz, ws = wx[keep_mask], wy[keep_mask], wz[keep_mask], ws[keep_mask]
yaws = rng.uniform(-180.0, 180.0, size=wx.size)
picks = rng.integers(0, 100000, size=wx.size)

os.makedirs(OUT, exist_ok=True)
for old in glob.glob(os.path.join(OUT, "20_ls_plants_grass_*.json")):
    os.remove(old)

tiles: dict[tuple[int, int], list[str]] = {}
for x, y, z, s, yaw, pk in zip(wx, wy, wz, ws, yaws, picks):
    b = classify_biome(float(x), float(y), float(z), int(s))
    pal = BIOME_PALETTES[b]
    if not pal:
        continue
    mname = pal[int(pk) % len(pal)]
    vhash, low = MODELS[mname]
    cx, cy = int(math.floor(x / 254.0)), int(math.floor(y / 254.0))
    arr = tiles.setdefault((cx, cy), [])
    # Cap at 520 grass tufts per 254 m tile (stays well within the 2,200 object budget)
    if len(arr) >= 520:
        continue
    reach = 60 if b in ("hills", "forest", "farm") else 54
    arr.append(
        f'{{"name":"lsg_{-cx:02d}_{cy:02d}_{len(arr):03d}",'
        f'"visual_hash64":"{vhash}","collision_hash64":"0x0000000000000000",'
        f'"x":{x:.2f},"y":{y:.2f},"z":{z:.3f},"stream":{reach},'
        f'"solid":0,"plant":1,"rx":0,"ry":0,"rz":{yaw:.1f},"low":{low:.3f}}}'
    )

total = 0
for (cx, cy), arr in tiles.items():
    total += len(arr)
    fname = os.path.join(OUT, f"20_ls_plants_grass_{-cx:02d}_{cy:02d}.json")
    with open(fname, "w", encoding="utf-8") as f:
        f.write('{"format":"ocean-bridge-addon-v1","props":[\n' + ",\n".join(arr) + "\n]}\n")

print(f"grass_cover: placed {total} tufts across {len(tiles)} tiles in {time.time() - t0:.1f}s")

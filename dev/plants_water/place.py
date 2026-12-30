"""Places distance-streamed vegetation tiles (one JSON per 254 m cell) across the connected island.

Usage: place.py <out_folder> x0 y0 x1 y1 [land_override.npz]
Uses OB_WORK_DIR and OB_MOD_ROOT environment variables.
"""
import collections
import csv
import glob
import json
import math
import os
import re
import sys
import time
import zlib

import numpy as np

WORK = os.environ["OB_WORK_DIR"]
MOD_ROOT = os.environ["OB_MOD_ROOT"]


def _addon_dir(mod_root: str) -> str:
    plugins = os.path.join(mod_root, "plugins")
    if os.path.isdir(plugins):
        for name in os.listdir(plugins):
            low = name.lower()
            if low in ("ocean-bridge", "oceanbridge") or low.endswith("-ocean-bridge"):
                cand = os.path.join(plugins, name, "addons")
                if os.path.isdir(cand):
                    return cand
    return os.path.join(plugins, "ocean-bridge", "addons")


ADD = _addon_dir(MOD_ROOT)
CAP = 1400
HY = 1.12
NODE = 32.0
out = sys.argv[1]
bx = tuple(map(float, sys.argv[2:6]))
t0 = time.time()

os.chdir(WORK)
L = np.load(os.path.join(WORK, "rest", "land_all.npz"))
A = L["z"]
X0, Y0 = int(L["x0"]), int(L["y0"])
DB = (-10874, 11434, -8314, 12970)
M = np.load("mask.npy").copy()
soil = np.load("soil.npy")
W = np.load("watergrid.npy")
S = A.copy()

land_ov = sys.argv[6] if len(sys.argv) > 6 else os.path.join(WORK, "gnd", "land_test2.npz")
if os.path.isfile(land_ov) and os.path.isfile("desert_drawn.npz"):
    w = (slice(DB[1] - Y0, DB[3] - Y0), slice(DB[0] - X0, DB[2] - X0))
    N = np.load(land_ov)["z"][w]
    d = np.load("desert_drawn.npz")
    a = A[w]
    real = (N < a - 0.1) & (d["top"] > N + 0.1)
    S[w] = np.where(real, a, N)
    r = d["r"]
    m = M[w]
    m |= (r & 1) | (r & 2) | (r & 8)


def samp(Z, x, y):
    u = np.asarray(x) - X0
    v = np.asarray(y) - Y0
    j = np.floor(u).astype(int)
    i = np.floor(v).astype(int)
    f = u - j
    g = v - i
    return (Z[i, j] * (1 - f) + Z[i, j + 1] * f) * (1 - g) + (Z[i + 1, j] * (1 - f) + Z[i + 1, j + 1] * f) * g


def grow(m, r):
    o = m.copy()
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if (dx or dy) and dx * dx + dy * dy <= r * r + 0.5:
                o |= np.roll(np.roll(m, dy, 0), dx, 1)
    return o


ROAD = (M & 3) > 0
PAVE = (M & 4) > 0
BUILT = (M & 8) > 0
BK = [ROAD | PAVE | BUILT]
for r in (1, 2, 3):
    BK.append(grow(BK[0], r))
RD = [ROAD | BUILT]
RD.append(grow(RD[0], 1))

R = [
    (r["biome"], re.compile(r["source_pattern"]), r["kind"], [n for n in r["target_candidates"].split("|") if n])
    for r in csv.DictReader(open("mapping.csv"))
]
C = {
    r["name"]: dict(
        x=float(r["size_x"]),
        y=float(r["size_y"]),
        h=float(r["size_z"]) + float(r["lowest_z"]),
        low=float(r["lowest_z"]),
        lod=float(r["game_view_distance"] or 0),
        v=r["visual_hash64"],
    )
    for r in csv.DictReader(open("catalogue_vegetation.csv"))
}
SZ = {k: v[1][2] for k, v in json.load(open("v_sizes.json")).items()}


def biome(x, y, z, s):
    gx, gy = x + 10850, y - 9090
    if z < 5 and s in (18, 19, 20, 22, 23, 24):
        return "shore"
    if 1550 < gx < 2950 and 4250 < gy < 5350 and z < 90:
        return "farm"
    if -24 <= gx <= 2960 and 2300 < gy < 4260:
        return "desert"
    if gy >= 4260 or (gx < -900 and gy > 3000):
        return "forest"
    if gy > 560:
        return "hills"
    return "city"


P = [p for p in json.load(open("v_plants.json")) if bx[0] <= p[1] < bx[2] and bx[1] <= p[2] < bx[3]]
cnt = collections.Counter()
cnt["source_places"] = len(P)
cand = []
OFF = [(0, 0)] + [(round(r * math.cos(k * math.pi / 4), 2), round(r * math.sin(k * math.pi / 4), 2)) for r in (1, 2) for k in range(8)]
pick = {}

for p in P:
    n, x, y, z = p[:4]
    i, j = math.floor(y) - Y0, math.floor(x) - X0
    if not (3 < i < A.shape[0] - 4 and 3 < j < A.shape[1] - 4):
        cnt["off_map"] += 1
        continue
    b = biome(x, y, z, int(soil[i, j]))
    row = next((r for r in R if r[0] in ("*", b) and r[1].search(n)), None)
    if not row or row[2] == "skip":
        cnt["skipped"] += 1
        continue
    s0 = float(S[i, j])
    sc = max(p[9], 0.05)
    H = max(SZ.get(n, 1.5), 0.2) * sc
    key = zlib.crc32(f"{x:.2f} {y:.2f}".encode())
    ck = (n, b, round(H, 1))
    q = pick.get(ck)
    if q is None:
        e = sorted((abs(math.log(max(C[c]["h"], 0.05) / H)), c) for c in row[3])
        q = pick[ck] = [c for v, c in e if v <= e[0][0] + 0.22]
    c = q[key % len(q)]
    m = C[c]
    kind = row[2]
    wd = (m["x"] + m["y"]) / 2
    h = m["h"]
    nb = S[i - 1 : i + 3, j - 1 : j + 3]
    if abs(z - s0) > 1.5 and not nb.min() - 0.7 < z < nb.max() + 0.7:
        cnt["off_ground"] += 1
        continue
    if W[i, j] > s0 + 0.25 or s0 < 0.35:
        if not re.search("reed|cat_tail|cane", n) or max(W[i, j], 0.3) - s0 > 1.2:
            cnt["in_water"] += 1
            continue
    rr = 1 if kind == "tree" else min(3, max(1, int(round(wd * 0.4))))
    street = False
    ok = None
    for dx, dy in OFF[: 1 if kind == "tree" and b == "city" else 17]:
        u, v = int(math.floor(y + dy)) - Y0, int(math.floor(x + dx)) - X0
        if not BK[rr][u, v]:
            ok = (dx, dy)
            break
    if ok is None:
        if kind == "tree" and not RD[1][i, j]:
            street = True
            ok = (0, 0)
        else:
            cnt["blocked"] += 1
            continue
    x += ok[0]
    y += ok[1]
    X, Y, Z_, w_ = -p[4], -p[5], -p[6], p[7]
    yaw = math.degrees(math.atan2(2 * (X * Y + Z_ * w_), 1 - 2 * (Y * Y + Z_ * Z_)))
    reach = (330 if h >= 12 else 240 if h >= 6 else 170) if kind == "tree" else (120 if h >= 1.5 else 80) if kind == "bush" else 70
    if m["lod"]:
        reach = min(reach, m["lod"] * 1.6)
    rk = (
        0 if street else 0 if kind == "tree" else 1 if kind == "bush" else 2,
        (key >> 7) % 1000 / 1000 - (0.25 if h > 12 else 0) - (0.3 if kind == "bush" and h > 2 else 0),
    )
    cand.append((rk, c, x, y, yaw, reach, kind, wd, h, street, n, b, (key >> 5) % 7))

cand.sort(key=lambda q: q[0])

gx0, gy0 = bx[0] - 400, bx[1] - 400
nx, ny = int((bx[2] - bx[0] + 800) / NODE) + 1, int((bx[3] - bx[1] + 800) / NODE) + 1
nX = gx0 + NODE * np.arange(nx)
nY = gy0 + NODE * np.arange(ny)
load = np.zeros((ny, nx), np.int32)
half = NODE * 0.7072


def nodes(x, y, r):
    a = max(int((x - r - gx0) // NODE), 0)
    b = min(int((x + r - gx0) // NODE) + 2, nx)
    c = max(int((y - r - gy0) // NODE), 0)
    e = min(int((y + r - gy0) // NODE) + 2, ny)
    return slice(c, e), slice(a, b), (nX[None, a:b] - x) ** 2 + (nY[c:e, None] - y) ** 2 <= r * r


for f in glob.glob(os.path.join(ADD, "*.json")):
    if "properties" in f or os.path.basename(f).startswith("20_"):
        continue
    for q in json.load(open(f)).get("props", []):
        r = q.get("stream") or 700
        s = nodes(q["x"], q["y"], r + min(250, r * 0.12) + half)
        if s[2].size:
            load[s[0], s[1]] += s[2]

base = load.copy()
free = np.maximum(CAP - base, 0)
T = dict(tree=(base + free * 0.62).astype(np.int32), bush=(base + free * 0.95).astype(np.int32), cover=np.full_like(base, CAP))
grid = {}
keep = []
for q in cand:
    _, c, x, y, yaw, reach, kind, wd, h, street = q[:10]
    md = max(2.2, wd * 0.28) if kind == "tree" else max(0.8, wd * 0.45)
    a, b = int(x // 4), int(y // 4)
    clash = False
    for u in range(a - 1, a + 2):
        for v in range(b - 1, b + 2):
            for px, py, pm in grid.get((u, v), ()):
                if (px - x) ** 2 + (py - y) ** 2 < max(md, pm * 0.6) ** 2:
                    clash = True
    if clash:
        continue
    s = nodes(x, y, reach * HY + half)
    v = load[s[0], s[1]]
    if ((v >= T[kind][s[0], s[1]]) & s[2]).any():
        continue
    v += s[2]
    grid.setdefault((a, b), []).append((x, y, md))
    keep.append(q)

K = np.array([(q[2], q[3]) for q in keep]).reshape(-1, 2)
rad = np.array([0.4 if q[6] == "tree" else max(0.2, q[7] / 6) for q in keep])
mid = samp(S, K[:, 0], K[:, 1])
ring = np.min([samp(S, K[:, 0] + rad * math.cos(k * math.pi / 4), K[:, 1] + rad * math.sin(k * math.pi / 4)) for k in range(8)], 0)
feet = np.maximum(np.minimum(mid, ring), mid - 0.5)

for d in ("main", "street"):
    os.makedirs(f"{out}/{d}", exist_ok=True)
    for old_f in glob.glob(f"{out}/{d}/20_ls_plants_*.json"):
        os.remove(old_f)

tiles = {}
for q, z in zip(keep, feet):
    cx, cy = int(q[2] // 254), int(q[3] // 254)
    k = ("street" if q[9] else "main", cx, cy)
    l = tiles.setdefault(k, [])
    m = C[q[1]]
    l.append(
        f'{{"name":"lsp_{-cx:02d}_{cy:02d}_{"s" if q[9] else ""}{len(l):03d}",'
        f'"visual_hash64":"{m["v"]}","collision_hash64":"0x0000000000000000",'
        f'"x":{q[2]:.2f},"y":{q[3]:.2f},"z":{z:.3f},"stream":{q[5]:.0f},'
        f'"solid":{int(q[6]=="tree")},"plant":1,"rx":0,"ry":0,"rz":{q[4]:.1f},"low":{m["low"]:.3f}}}'
    )

for (d, cx, cy), l in tiles.items():
    fname = f'{out}/{d}/20_ls_plants_{"street_" if d == "street" else ""}{-cx:02d}_{cy:02d}.json'
    open(fname, "w").write('{"format":"ocean-bridge-addon-v1","props":[\n' + ",\n".join(l) + "\n]}\n")

print("kept", len(keep), "tiles", len(tiles), "elapsed", round(time.time() - t0, 1), "s")

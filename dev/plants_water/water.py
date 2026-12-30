"""Generates inland water quads (lakes, reservoirs, ponds, rivers above sea level) from the predecessor title.

Outputs out/water/quads.csv, v_quads.json, and watergrid.npy on the island heightfield grid.
Uses OB_WORK_DIR environment variable.
"""
import collections
import csv
import json
import math
import os
import xml.etree.ElementTree as ET

import numpy as np

WORK = os.environ["OB_WORK_DIR"]
os.chdir(WORK)
os.makedirs(os.path.join("out", "water"), exist_ok=True)

L = np.load(os.environ.get("OB_LAND_ALL", os.path.join(WORK, "rest", "land_all.npz")))
A = L["z"]
X0, Y0 = int(L["x0"]), int(L["y0"])
SEA = 0.3
STEP = 0.5

g = lambda i, k: float(i.find(k).get("value"))
Q = []
for i in ET.parse("src5/water.xml").getroot().find("WaterQuads"):
    if g(i, "z") > 1:
        Q.append([
            int(g(i, "minX")) - 10850,
            int(g(i, "minY")) + 9090,
            int(g(i, "maxX")) - 10850,
            int(g(i, "maxY")) + 9090,
            round(g(i, "z"), 3),
            int(g(i, "Type")),
            "quad_" + {30: "lake", 160: "reservoir160", 196: "reservoir196"}.get(int(round(g(i, "z"))), "inland"),
        ])
nq = len(Q)

z = np.load("v_water_tris.npz")
T = z["t"]
lab = np.load("v_water_label.npy")
parts = {p["label"]: p for p in json.load(open("v_water_parts.json"))}


def raster(t, s):
    P = []
    for a, b, c in t:
        n = int(np.ceil(max(np.linalg.norm((b - a)[:2]), np.linalg.norm((c - a)[:2]), np.linalg.norm((c - b)[:2])) / (s / 3))) + 1
        u, v = np.meshgrid(np.arange(n + 1) / n, np.arange(n + 1) / n)
        m = u + v <= 1 + 1e-9
        P.append(a + u[m][:, None] * (b - a) + v[m][:, None] * (c - a))
    P = np.concatenate(P)
    q = np.floor(P[:, :2] / s).astype(int)
    o = {}
    for (x, y), h in zip(map(tuple, q), P[:, 2]):
        o.setdefault((x, y), []).append(h)
    return {k: (float(np.median(v)), len(v)) for k, v in o.items()}


def rects(cells, H, G2):
    N = set(cells)
    N0 = set(cells)
    R = []
    memo = {}

    def ok(x, y):
        if (x, y) in N0:
            return True
        k = (x, y)
        if k not in memo:
            i, j = y * 2 - Y0, x * 2 - X0
            q = A[i : i + 2, j : j + 2]
            memo[k] = bool(q.size == 4 and q.min() > H + 0.05) or (k in G2 and G2[k][0] >= H)
        return memo[k]

    while N:
        x0, y0 = min(N, key=lambda c: (c[1], c[0]))
        x1, y1 = x0 + 1, y0 + 1
        go = True
        while go:
            go = False
            for d in range(4):
                e = (
                    [(x1, y) for y in range(y0, y1)] if d == 0
                    else [(x, y1) for x in range(x0, x1)] if d == 1
                    else [(x0 - 1, y) for y in range(y0, y1)] if d == 2
                    else [(x, y0 - 1) for x in range(x0, x1)]
                )
                if len(e) > 120:
                    continue
                if sum(c in N for c in e) * 3 >= len(e) and all(ok(*c) for c in e):
                    x1 += d == 0
                    y1 += d == 1
                    x0 -= d == 2
                    y0 -= d == 3
                    go = True
        for x in range(x0, x1):
            for y in range(y0, y1):
                N.discard((x, y))
        R.append((x0, y0, x1, y1))
    return R


G2 = {}
for l in np.unique(lab):
    p = parts[int(l)]
    t = T[lab == l]
    nz = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    fl = np.abs(nz[:, 2]) / (np.linalg.norm(nz, axis=1) + 1e-9)
    if p["hi"][2] <= SEA + 0.05 or p["area"] < 12:
        continue
    run = math.hypot(p["hi"][0] - p["lo"][0], p["hi"][1] - p["lo"][1])
    grade = (p["hi"][2] - p["lo"][2]) / max(run, 1)
    if grade > 0.09 and p["hi"][2] - p["lo"][2] > 1:
        continue
    t = t[fl > 0.5]
    if not len(t):
        continue
    flat = p["hi"][2] - p["lo"][2] < 0.35
    # Keep 2 m precision for curved urban ponds/pools (< 15000 m2 and flat) and 4 m for broad rivers
    s = 2 if (p["area"] < 15000 and flat) else 4
    f = raster(t, s / 4)
    C = {}
    for (x, y), (h, _) in f.items():
        C.setdefault((x // 4, y // 4), []).append(h)
    C = {k: (float(np.median(v)), len(v)) for k, v in C.items() if len(v) >= 8}
    hh = np.median(t[:, :, 2])
    for c, (h, _) in C.items():
        if h <= SEA + 0.05:
            continue
        H = round(float(hh), 2) if flat else round(round(h / STEP) * STEP + 0.02, 2)
        for i in range(s // 2):
            for j in range(s // 2):
                k = (c[0] * s // 2 + i, c[1] * s // 2 + j)
                if k not in G2 or G2[k][0] < H:
                    G2[k] = (H, p["model"])

# Trim 2 m river/pond/pool edge cells that overhang lower ground (water sticking out past the bank into air).
for _ in range(6):
    drop = []
    for (i, j), (H, _m) in G2.items():
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nk = (i + di, j + dj)
            if nk in G2 and G2[nk][0] >= H - 0.65:
                continue
            ny, nx = nk[1] * 2 - Y0, nk[0] * 2 - X0
            if 0 <= ny < A.shape[0] - 2 and 0 <= nx < A.shape[1] - 2:
                nq_ground = A[ny : ny + 2, nx : nx + 2]
                if nq_ground.size == 4 and float(nq_ground.min()) < H - 0.38:
                    cy, cx = j * 2 - Y0, i * 2 - X0
                    cq = A[cy : cy + 2, cx : cx + 2]
                    # Trim if the cell is exposed above ground (mean below water)
                    if cq.size == 4 and float(cq.mean()) < H - 0.05:
                        drop.append((i, j))
                        break
    if not drop:
        break
    for k in drop:
        del G2[k]

by = collections.defaultdict(list)
for (i, j), (H, m) in G2.items():
    by[H, m].append((i, j))
model_quads = []
for (H, m), c in by.items():
    for a, b, c_, d in rects(c, H, G2):
        model_quads.append([a * 2, b * 2, c_ * 2, d * 2, H, 0, m])
# Sort largest lakes/ponds/rivers first so key water bodies never exceed the engine's 4096-quad cap
model_quads.sort(key=lambda q: -(q[2] - q[0]) * (q[3] - q[1]))
MAX_MODEL_QUADS = 1000
Q.extend(model_quads[:MAX_MODEL_QUADS])

W = np.full(A.shape, -99, np.float32)
for q in Q:
    x0, y0, x1, y1, h, s = q[:6]
    a = max(x0 - X0, 0), max(y0 - Y0, 0), min(x1 - X0, A.shape[1]), min(y1 - Y0, A.shape[0])
    if a[2] <= a[0] or a[3] <= a[1]:
        continue
    v = (np.arange(a[1], a[3]) + Y0 + 0.5 - y0) / (y1 - y0)
    u = (np.arange(a[0], a[2]) + X0 + 0.5 - x0) / (x1 - x0)
    U, V = np.meshgrid(u, v)
    m = {0: U > -1, 1: U + V <= 1, 2: U <= V, 3: U + V >= 1, 4: U >= V}[s]
    w = W[a[1] : a[3], a[0] : a[2]]
    w[m] = np.maximum(w[m], h)

np.save("watergrid.npy", W)
json.dump([[int(v) for v in q[:4]] + [float(q[4]), int(q[5]), q[6]] for q in Q], open("v_quads.json", "w"))
csv.writer(open(os.path.join("out", "water", "quads.csv"), "w", newline="")).writerows(
    [["min_x", "min_y", "max_x", "max_y", "height", "shape", "source"]] + Q
)
print("water quads:", len(Q), "from xml:", nq, "from models:", len(Q) - nq)

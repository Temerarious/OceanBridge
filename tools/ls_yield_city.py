"""ls_yield.py for any area at once: blocks of 256 m side by side, from the scratch folder of ls_buildings.py (cells/ = drawn, solid/ = collision).

usage: ls_yield_city.py <land.npz> <scratch folder> <out land.npz> [x0 y0 x1 y1 (world)]"""
import collections
import glob
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ls_yield as Y

B, E = 256, 8


def init(land, tmp):
    global Z, X0, Y0, TMP
    q = np.load(land)
    X0, Y0, TMP = int(q['x0']), int(q['y0']), tmp
    Z = np.pad(q['z'], E, 'edge')


def level(t, X, Yy, W, H):
    t = t[(t[..., 0].max(1) > X) & (t[..., 0].min(1) < X + W) & (t[..., 1].max(1) > Yy) & (t[..., 1].min(1) < Yy + H)].astype(float)
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    return t[np.abs(n[:, 2]) > .5 * np.linalg.norm(n, axis=1)]


def points(files, key, X, Yy, W, H):
    c, p = [np.zeros(0, int)], [np.zeros(0)]
    for f in files:
        t = np.load(f)
        t = level(t if key is None else t[key], X, Yy, W, H)
        if len(t):
            q, _ = Y.samples(t)
            i = np.rint(q[:, :2] - [X, Yy]).astype(int)
            ok = (i >= 0).all(1) & (i[:, 0] < W) & (i[:, 1] < H)
            c.append(i[ok, 1] * W + i[ok, 0])
            p.append(q[ok, 2])
    return np.concatenate(c), np.concatenate(p)


def block(b):
    x, y, w, h = b
    X, Yy, W, H = x - E, y - E, w + 2 * E, h + 2 * E
    g = Z[y - Y0:y - Y0 + H, x - X0:x - X0 + W].astype(float)      # Z has the margin already
    cx, cy = x // B, y // B
    near = [(i, j) for i in range(cx - 1, (x + w - 1) // B + 2) for j in range(cy - 1, (y + h - 1) // B + 2)]
    cell, p = points([f for i, j in near for f in glob.glob(f'{TMP}/solid/{i}_{j}__*.npy')], None, X, Yy, W, H)
    dc, dp = points([f for i, j in near for f in glob.glob(f'{TMP}/cells/{i}_{j}__*.npz')], 'p', X, Yy, W, H)
    G = g.ravel()
    d, dd, n = p - G[cell], dp - G[dc], W * H

    def low(m):
        a = np.full(n, np.inf)
        np.minimum.at(a, cell[m], p[m])
        return a.reshape(H, W)
    at = np.abs(d) < 1.0
    l1, deep = low(at), low(d < -1.0)
    deep[(g < -.5) | (g - np.where(np.isfinite(deep), deep, 0) > 25)] = np.inf      # under water, or too deep to belong to this ground
    sky = np.full(n, -np.inf)
    np.maximum.at(sky, cell[d < -1.0], p[d < -1.0])
    sky = sky.reshape(H, W)
    shown, shown_low = np.zeros(n, bool), np.zeros(n, bool)
    shown[dc[np.abs(dd) < 1.0]] = True
    shown_low[dc[dd < -1.0]] = True
    shown, shown_low = shown.reshape(H, W), shown_low.reshape(H, W)
    under_it = np.isfinite(deep)
    lidded = under_it & (np.where(under_it, sky, 0) - np.where(under_it, deep, 0) > 1.8)
    has, blank = np.isfinite(l1) & shown, np.isfinite(l1) & ~shown
    lid = under_it & ~has & ~blank & ~lidded & (g > -5)            # the open sea bed keeps its shape
    opening, bed = lid & shown_low, lid & ~shown_low
    floor = np.where(has | opening, np.minimum(l1, deep), np.inf)
    under = Y.spread(floor, 2, np.minimum) - .25
    solid = ~Y.spread(~(has | opening), 1, np.maximum)
    new = np.where(solid, np.minimum(g, under), np.where(has & ~solid, np.minimum(g, l1 - .08), g))
    new = np.where(blank, np.minimum(g, l1 - .02), new)
    new = np.where(bed, deep - .02, new)
    s = np.s_[E:-E, E:-E]
    m = lambda a: int(a[s].sum())

    def poke(k):
        i, j = np.divmod(cell, W)
        r, c = i / 2, j / 2
        k2 = k[::2, ::2]
        i, j = r.astype(int).clip(0, k2.shape[0] - 2), c.astype(int).clip(0, k2.shape[1] - 2)
        u, v = r - i, c - j
        t = k2[i, j] * (1 - u) * (1 - v) + k2[i + 1, j] * u * (1 - v) + k2[i, j + 1] * (1 - u) * v + k2[i + 1, j + 1] * u * v
        o = at & shown.ravel()[cell]
        return np.unique(cell[o & (t > p + .03)]).size, np.unique(cell[o]).size
    a, b_ = poke(g), poke(new)
    return b, new[s].astype('float32'), dict(land=w * h, real=m(has), undrawn=m(blank), openings=m(opening), beds=m(bed), closed_rooms=m(under_it & ~has & lidded), lowered=m(new < g - .01),
                                             deep_1m=m(new < g - 1), raised=m(new > g + .01), above_solid=m(new > np.where(np.isfinite(l1), l1, np.inf) + .05), poke_before=a[0], poke_after=b_[0], points=b_[1])


if __name__ == '__main__':
    t0 = time.time()
    q = np.load(sys.argv[1])
    z, x0, y0 = q['z'].copy(), int(q['x0']), int(q['y0'])
    box = [int(float(v)) for v in sys.argv[4:8]] or [x0, y0, x0 + z.shape[1], y0 + z.shape[0]]
    todo = []
    for i in range(box[0] // B, (box[2] - 1) // B + 1):
        for j in range(box[1] // B, (box[3] - 1) // B + 1):
            x, y = max(i * B, box[0], x0), max(j * B, box[1], y0)
            w, h = min((i + 1) * B, box[2], x0 + z.shape[1]) - x, min((j + 1) * B, box[3], y0 + z.shape[0]) - y
            if w > 0 and h > 0:
                todo.append((x, y, w, h))
    S = collections.Counter()
    with ProcessPoolExecutor(8, initializer=init, initargs=(sys.argv[1], sys.argv[2])) as ex:
        for (x, y, w, h), new, s in ex.map(block, todo):
            z[y - y0:y - y0 + h, x - x0:x - x0 + w] = new
            S.update(s)
    np.savez_compressed(sys.argv[3], z=z, kind=q['kind'], x0=q['x0'], y0=q['y0'])
    print(len(todo), 'blocks', dict(S), f'show-through {S["poke_before"] / max(1, S["points"]):.1%} -> {S["poke_after"] / max(1, S["points"]):.1%}', round(time.time() - t0, 1), 's')

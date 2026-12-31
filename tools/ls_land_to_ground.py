"""Fits the land to the ground that is seen: it never sticks out of the blended ground of ls_soft_ground.py, and lies just under it where the two are near.

In the hills one stands on the old solid ground, and the land lies metres lower on purpose. It stays there: it comes up only where it is
less than a metre too low, and less and less from there to NEAR, so that no step stands where the one goes over into the other.

usage: ls_land_to_ground.py <settings of ls_soft_ground.py> <land.npz> <out.npz>
Afterwards ls_clear_ground.py keeps the result under roads and floors, and ls_rebuild_land.py makes the tiles."""
import json
import os
import struct
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ls_clear_ground import STEP, drawn_land, reach  # noqa: E402

UNDER, FULL, NEAR = .05, 1.0, 3.0               # metres: how far below the seen ground; raised in full up to FULL; further apart than NEAR they have nothing to do with each other
FADE = 6                                        # metres over which the change dies away beside the ground


def heights(t):
    """(x, y, height) at every whole metre that lies under a triangle seen from above; a point on an edge comes more than once"""
    out = [np.zeros((0, 3))]
    lo, hi = np.ceil(t[:, :, :2].min(1) - 1e-6).astype(int), np.floor(t[:, :, :2].max(1) + 1e-6).astype(int)
    size = hi - lo + 1
    ok = (size > 0).all(1)
    t, lo, size = t[ok], lo[ok], size[ok]
    for w, h in np.unique(size, axis=0):
        k = (size == (w, h)).all(1)
        gx, gy = (v.ravel() for v in np.meshgrid(np.arange(w), np.arange(h)))
        for q, at in zip(np.array_split(t[k], k.sum() * w * h // 2000000 + 1), np.array_split(lo[k], k.sum() * w * h // 2000000 + 1)):
            x, y = at[:, :1] + gx, at[:, 1:] + gy
            a, u, v = q[:, 0], q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]
            d = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
            with np.errstate(all='ignore'):
                px, py = x - a[:, :1], y - a[:, 1:2]
                b = (px * v[:, 1:2] - py * v[:, :1]) / d[:, None]
                c = (u[:, :1] * py - u[:, 1:2] * px) / d[:, None]
                on = (np.abs(d) > 1e-9)[:, None] & (b >= -1e-6) & (c >= -1e-6) & (b + c <= 1 + 1e-6)
            z = a[:, 2:] + np.where(on, b, 0) * u[:, 2:] + np.where(on, c, 0) * v[:, 2:]
            out.append(np.stack([x[on], y[on], z[on]], 1))
    return np.concatenate(out)


def beside(a):
    """the sum of the four neighbours; nothing lies beyond the border"""
    p = np.pad(a, 1)
    return p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]


def fit(z, seen):
    """the land `z` a little under `seen` (nan: nothing seen there). The land has a point every STEP metres, so between them it is lowered until it stays under"""
    has = np.isfinite(seen) & (np.abs(z - np.nan_to_num(seen)) < NEAR)
    change = np.where(has, np.nan_to_num(seen) - UNDER - z, 0).astype('f4')
    change = np.where(change > FULL, np.maximum(FULL * (NEAR - UNDER - change) / (NEAR - UNDER - FULL), 0), change).astype('f4')
    near, known = change.copy(), has.copy()     # beside the ground the change dies away, so that no step stands there
    for i in range(1, FADE):
        n, v = beside(known.astype('f4')), beside(np.where(known, near, 0))
        new = ~known & (n > 0)
        near[new] = (v[new] / n[new]) * (1 - 1 / (FADE - i + 1))
        known |= new
    out = z + np.where(has, change, np.where(known, near, 0))
    for _ in range(6):
        over = np.where(has, drawn_land(out) - (np.nan_to_num(seen) - UNDER * .4), 0)
        if not (over > .005).any():
            break
        out = out - reach(np.maximum(over, 0), STEP - 1, np.maximum)
    return out.astype(z.dtype)


def start(settings, land, x0, y0):
    global G, A, Z, X0, Y0
    import ls_soft_ground as G
    A, X0, Y0 = settings, x0, y0
    G.start(A, False)
    Z = np.load(land, mmap_mode='r')


def piece(p):
    """(cells of the land, heights) of one piece: at each point the surface nearest to the land"""
    with open(f'{A["out"]}/{p["name"]}.zdr', 'rb') as f:
        raw = f.read()
    r = G.ZDR.Resource(raw[16:], struct.unpack_from('<I', raw, 8)[0] & 0x7FFFFFF0)
    g = next(l for l in G.ZDR.Drawable(r, 0).lods if l)[0].geometries[0]
    q = G.D.positions(r.gfx, g.vb.data, G.D._vertices(g), g.slots[0][1]).astype(float) + [p['x'] - X0, p['y'] - Y0, p['z']]
    h = heights(q[G.D.corners(bytes(r.gfx[g.ib.data:g.ib.data + g.ib.count * g.ib.stride]))])
    c, r = h[:, 0].astype(int), h[:, 1].astype(int)
    ok = (c >= 0) & (r >= 0) & (c < Z.shape[1]) & (r < Z.shape[0])
    c, r, h = c[ok], r[ok], h[ok, 2]
    if not len(h):
        return np.zeros(0, int), h
    box = np.s_[r.min():r.max() + 1, c.min():c.max() + 1]
    off = np.abs(h - np.asarray(Z[box])[r - r.min(), c - c.min()])
    cell = r * Z.shape[1] + c
    o = np.lexsort((off, cell))
    cell, first = np.unique(cell[o], return_index=True)
    return cell, h[o][first]


def main(settings, land, out):
    t0, q = time.time(), np.load(land)
    with open(settings) as f:
        a = json.load(f)
    z, x0, y0 = q['z'].astype('<f4'), int(q['x0']), int(q['y0'])
    flat = out[:-4] + '_was.npy'
    np.save(flat, z)
    with open(a['out'] + '/boxes.json') as f:
        props = json.load(f)
    seen, z_ = np.full(z.size, np.nan, '<f4'), z.reshape(-1)
    with ProcessPoolExecutor(6, initializer=start, initargs=(a, flat, x0, y0)) as ex:
        for cell, h in ex.map(piece, props, chunksize=4):
            old = seen[cell]
            better = ~(np.abs(old - z_[cell]) <= np.abs(h - z_[cell]))
            seen[cell[better]] = h[better]
    seen = seen.reshape(z.shape)
    new, e, w = np.empty_like(z), 16, 1024
    for r in range(0, z.shape[0], w):
        i, j = max(r - e, 0), min(r + w + e, z.shape[0])
        new[r:r + w] = fit(z[i:j], seen[i:j])[r - i:r - i + w]
    np.savez(out, z=new, kind=q['kind'], x0=x0, y0=y0)
    os.remove(flat)
    has = np.isfinite(seen) & (np.abs(z - np.nan_to_num(seen)) < NEAR)
    for name, v in (('before', z), ('after', new)):
        d = (drawn_land(v) - seen)[has]
        print(name, 'land against seen ground, m: 1/10/50/90/99 % at', np.percentile(d, [1, 10, 50, 90, 99]).round(2).tolist(), 'sticking out', int((d > .01).sum()), 'm2, more than 20 cm below', int((d < -.2).sum()), 'm2 of', len(d))
    print(round(time.time() - t0), 's')


if __name__ == '__main__':
    main(*sys.argv[1:])

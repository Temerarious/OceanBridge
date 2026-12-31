"""Fills the narrow pits in the land and takes off its narrow peaks, but keeps it under everything that the game draws.

usage: ls_fill_pits.py <land.npz> <mods/stream/addon> <plugins/.../addons> <VISE scripts> <out.npz> [heights before ls_clear_ground.py, .npy] [folder with lay_z.npy]
lay_z.npy has the heights of the original ground: a peak goes only where that brings the land nearer to it.
The land was once pressed down point by point under cliffs and buildings. Where such a model ends, the pits show as dark holes.
Where ls_clear_ground.py cut into a bank beside a road, the step that it left becomes a slope."""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ls_clear_ground import STEP, points, reach  # noqa: E402

UNDER = .25                                     # how far the land stays below a drawn surface
SLOPE, FAR = .2, 8                              # a lowering fades by this much a metre, over at most so many points
WIDE = 2                                        # points: pits and peaks up to twice this wide go


def smooth(z, k=WIDE):
    """(height without narrow pits, height without narrow peaks) of a grid of points"""
    up = reach(reach(z, k, np.maximum), k, np.minimum)
    return up, reach(reach(z, k, np.minimum), k, np.maximum)


def bank(was, k, free, step=STEP):
    """land `k`, lowered from `was`, where the lowering fades out over the land beside it that is `free` (nothing stands on it or in it)"""
    d = was - k
    wide = d
    for _ in range(FAR):
        q = np.pad(wide, 1)
        side = np.maximum.reduce([q[:-2, 1:-1], q[2:, 1:-1], q[1:-1, :-2], q[1:-1, 2:]]) - SLOPE * step
        edge = np.maximum.reduce([q[:-2, :-2], q[2:, 2:], q[2:, :-2], q[:-2, 2:]]) - SLOPE * step * 2 ** .5
        wide = np.maximum(wide, np.maximum(side, edge))
    return np.where(free, was - wide, k).astype(k.dtype)


def fill(k, roof, off=None, wide=WIDE):
    """land points `k` with pits filled up to just under `roof` (lowest drawn surface above each point, inf: none), then peaks cut.
    off(z) tells how far heights are from the original ground: no cut may add to that"""
    cap = reach(roof, 1, np.minimum) - UNDER
    out = np.maximum(k, np.minimum(smooth(k, wide)[0], cap))
    flat = smooth(out, wide)[1]
    if off is not None:
        flat = np.where(off(flat) < off(out), flat, out)
    return np.where(np.isfinite(cap), np.minimum(out, np.maximum(flat, k)), flat).astype(k.dtype)


def start(z, x0, y0, vise):
    global Z, UP, X0, Y0, DW, ZDR
    import ls_rage9 as L
    DW, ZDR = L.tools(vise)
    Z, UP, X0, Y0 = np.load(z + '_k.npy', mmap_mode='r'), np.load(z + '_up.npy', mmap_mode='r'), x0, y0


def roofs(job):
    """(points, heights): the lowest drawn surface that filled land could reach, near each land point"""
    import ls_drawn as D
    path, places = job
    n, heights = [], []
    for key, parts in D.models(path, DW, ZDR).items():
        at = places.get(key)
        if at is None:
            continue
        for t, _, _, opaque in parts:
            if not opaque or not len(t):
                continue
            t = t.astype(float) + at
            m = t.mean(1)
            c, r = ((m[:, 0] - X0) / STEP).astype(int), ((m[:, 1] - Y0) / STEP).astype(int)
            ok = (c > 0) & (r > 0) & (c < Z.shape[1] - 1) & (r < Z.shape[0] - 1)
            t, c, r = t[ok], c[ok], r[ok]
            if not len(t):
                continue
            size = np.ptp(t, axis=1).max(1)
            t = t[(t[..., 2].min(1) < UP[r, c] + 3 + size) & (t[..., 2].max(1) > Z[r, c] - 3 - size)]
            if not len(t):
                continue
            p = points(t, .8)
            c, r = np.rint((p[:, 0] - X0) / STEP).astype(int), np.rint((p[:, 1] - Y0) / STEP).astype(int)
            ok = (c >= 0) & (r >= 0) & (c < Z.shape[1]) & (r < Z.shape[0])
            p, c, r = p[ok, 2], c[ok], r[ok]
            ok = (p > Z[r, c] - .05) & (p < UP[r, c] + 3)
            cell = r[ok] * Z.shape[1] + c[ok]
            o = np.lexsort((p[ok], cell))
            cell, first = np.unique(cell[o], return_index=True)
            n.append(cell)
            heights.append(p[ok][o][first])
    none = np.zeros(0)
    return np.concatenate(n + [none.astype(int)]), np.concatenate(heights + [none])


def main(land, stream, lists, vise, out, before=None, layers=None):
    t0 = time.time()
    q = np.load(land)
    z, x0, y0 = q['z'].astype('<f4'), int(q['x0']), int(q['y0'])
    k = z[::STEP, ::STEP].copy()
    tmp = out[:-4]
    np.save(tmp + '_k.npy', k)
    np.save(tmp + '_up.npy', smooth(k)[0])
    sys.path.insert(0, vise + '/stream-prop')
    import rhash
    jobs = []
    for name, folder in (('10_ls_city', 'lscity'), ('11_ls_rest', 'lsrest'), ('05_ls_bridge', 'lsbridge')):
        where = {}
        for p in json.load(open(f'{lists}/{name}.json'))['props']:
            if p['name'][:3] in ('lsc', 'lse', 'lsb'):
                where[p['name']] = where[rhash.joaat(p['name'])] = np.array([p['x'], p['y'], p['z']])
        jobs += [(f'{stream}/{folder}/{f}', where) for f in sorted(os.listdir(f'{stream}/{folder}')) if f.endswith(('.zdr', '.zdd'))]
    roof = np.full(k.size, np.inf, '<f4')
    with ProcessPoolExecutor(8, initializer=start, initargs=(tmp, x0, y0, vise)) as ex:
        for cell, p in ex.map(roofs, jobs, chunksize=16):
            roof[cell] = np.minimum(roof[cell], p)
    roof = roof.reshape(k.shape)
    np.save(tmp + '_roof.npy', roof)
    print(round(time.time() - t0), 's', len(jobs), 'files,', int(np.isfinite(roof).sum()), 'land points with something above', flush=True)
    new = k
    if before:
        was = np.load(before, mmap_mode='r')[::STEP, ::STEP]
        new = bank(np.asarray(was), k, ~np.isfinite(reach(roof, 1, np.minimum)))
        print('banks sloped at', int((new < k - .05).sum()), 'points')
    off = None
    if layers:
        ground = np.load(layers + '/lay_z.npy', mmap_mode='r')

        def off(h):
            return np.concatenate([np.abs(np.asarray(ground[r:r + 512:STEP, ::STEP]) - h[r // STEP:(r + 512) // STEP, :, None]).min(-1) for r in range(0, z.shape[0], 512)])
    new = fill(new, roof, off)
    new = np.where(k < .5, k, new)                                # the shore and the sea bed stay
    d = new - k
    print('raised', int((d > .05).sum()), 'lowered', int((d < -.05).sum()), 'of', k.size, 'points; most', float(d.max()), float(d.min()))
    full = z.copy()
    full[::STEP, ::STEP] = new
    np.savez(out, z=full, kind=q['kind'], x0=x0, y0=y0)
    print(round(time.time() - t0), 's')


if __name__ == '__main__':
    main(*sys.argv[1:])

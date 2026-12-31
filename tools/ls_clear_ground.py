"""Keeps the ground under every road, pavement and floor that the game draws, measured on the finished models.

usage: ls_clear_ground.py <land.npz> <mods/stream/addon> <plugins/.../addons> <folder with lay_z.npy, lay_m.npy> <VISE scripts> <out.npz>
The land has a point every 2 m. A point beside a road can lift a whole triangle over its edge, so points up to 2 m away give way too."""
import json
import os
import struct
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
PAVED = (1, 2, 3, 4, 5, 6, 7, 181)              # collision materials of streets and pavements
STEP = 2                                        # metres between two points of a tile
UNDER, BESIDE = .25, .08                        # how far below the surface: in the middle, at its edge
DEEP, DEEP_ROAD, BANK = 1.0, 3.0, 2.0           # land higher than this over a surface belongs there (tunnels, cellars, banks)


def reach(a, k, how):
    """the lowest or highest value within k cells"""
    for ax in (0, 1):
        p = np.pad(a, [(k, k) if i == ax else (0, 0) for i in (0, 1)], 'edge')
        a = how.reduce([np.take(p, range(s, s + a.shape[ax]), ax) for s in range(2 * k + 1)])
    return a


def points(t, step=.4):
    """even points on triangles, about one every `step` metres, their edges included"""
    n = np.maximum(np.ceil(np.max([np.linalg.norm(t[:, i] - t[:, (i + 1) % 3], axis=1) for i in range(3)], 0) / step), 1).astype(int)
    out = []
    for k in np.unique(n):
        i, j = np.meshgrid(np.arange(k + 1), np.arange(k + 1), indexing='ij')
        on = i + j <= k
        u, v = i[on] / k, j[on] / k
        q = t[n == k]
        out.append((q[:, None, 0] * (1 - u - v)[:, None] + q[:, None, 1] * u[:, None] + q[:, None, 2] * v[:, None]).reshape(-1, 3))
    return np.concatenate(out) if out else np.zeros((0, 3))


def level(t, least=.7):
    """the faces that one can stand on"""
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    return t[np.abs(n[:, 2]) > least * np.maximum(np.linalg.norm(n, axis=1), 1e-9)]


def spread(floor, cell, height, step=.8):
    """adds the deep surface cells that go on from a surface in `floor`, one after the other, without a jump of more than `step`"""
    o = np.argsort(cell)
    cell, height = cell[o], height[o]
    flat, w = floor.reshape(-1), floor.shape[1]
    todo = ~np.isfinite(flat[cell])
    sides = [a * w + b for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b]
    new = np.zeros(len(cell), bool)
    for s in sides:
        at = np.clip(cell + s, 0, flat.size - 1)
        new |= todo & (np.abs(flat[at] - height) < step)
    count = 0
    while new.any():
        i = np.flatnonzero(new)
        flat[cell[i]] = height[i]
        todo[i] = False
        count += len(i)
        new = np.zeros(len(cell), bool)
        for s in sides:
            j = np.searchsorted(cell, cell[i] + s)
            ok = j < len(cell)
            a, j = i[ok], j[ok]
            ok = (cell[j] == cell[a] + s) & todo[j] & (np.abs(height[j] - height[a]) < step)
            new[j[ok]] = True
    return count


def drawn_land(z):
    """the land as its tiles draw it, on every metre (either way of cutting a square gives nearly this)"""
    k = z[::STEP, ::STEP]
    i, j = [np.minimum(np.arange(n) / STEP, m - 1.001) for n, m in zip(z.shape, k.shape)]
    a, b = i.astype(int), j.astype(int)
    u, v = (i - a)[:, None], (j - b)[None]
    return k[np.ix_(a, b)] * (1 - u) * (1 - v) + k[np.ix_(a + 1, b)] * u * (1 - v) + k[np.ix_(a, b + 1)] * (1 - u) * v + k[np.ix_(a + 1, b + 1)] * u * v


def lower(z, floor, step=STEP):
    """the land `z` kept under the surface heights `floor` (inf: none there)

    Every point gives way by as much as the drawn land sticks out near it, not down to the height of the surface: so a slope stays a slope."""
    has = np.isfinite(floor)
    under = np.where(~reach(~has, step, np.maximum), UNDER, BESIDE)
    over = np.where(has, drawn_land(z) - np.where(has, floor, 0), 0)
    out = np.where(has & (over <= DEEP_ROAD), np.maximum(over + under, 0), 0)      # a surface far below (at a cliff, a wall) doesn't count
    own = np.where(has, z - np.where(has, floor, 0), 0)
    out = np.maximum(out, np.where(has & (own <= DEEP_ROAD), np.maximum(own + under, 0), 0))
    beside = reach(np.where(over <= BANK, out, 0), step, np.maximum)
    return (z - np.where(has, reach(out, step, np.maximum), beside)).astype(z.dtype)


def start(z, x0, y0, layers, vise):
    global Z, X0, Y0, LZ, LM, DW, ZDR
    import ls_rage9 as L
    DW, ZDR = L.tools(vise)
    Z, X0, Y0 = np.load(z, mmap_mode='r'), x0, y0
    LZ, LM = (np.load(f'{layers}/{n}.npy', mmap_mode='r') for n in ('lay_z', 'lay_m'))


def surfaces(job):
    """(cells, heights) of the surfaces of one file that the land could cover, only where one can also stand"""
    import ls_drawn as D
    path, places = job
    cells, heights, loose, deep = [], [], 0, []
    least = .35 if os.path.basename(path).startswith('lse') else .7       # hillsides are steeper than streets
    for key, parts in D.models(path, DW, ZDR).items():
        at = places.get(key)
        if at is None:
            continue
        for t, _, _, opaque in parts:
            t = level(t.astype(float), least) if opaque else t[:0]
            if not len(t):
                continue
            p = points(t) + at
            c, r = np.rint(p[:, 0] - X0).astype(int), np.rint(p[:, 1] - Y0).astype(int)
            ok = (c > 0) & (r > 0) & (c < Z.shape[1] - 1) & (r < Z.shape[0] - 1)
            p, c, r = p[ok, 2], c[ok], r[ok]
            if not len(p):
                continue
            r0, c0 = r.min(), c.min()
            box = np.s_[r0:r.max() + 1, c0:c.max() + 1]
            r, c = r - r0, c - c0
            z = np.asarray(Z[box])
            d = p - z[r, c]
            ok = (d > -DEEP_ROAD) & (d < .4)
            p, c, r, d = p[ok], c[ok], r[ok], d[ok]
            if not len(p):
                continue
            lz, lm = np.asarray(LZ[box])[r, c], np.asarray(LM[box])[r, c]
            hit = np.abs(lz - p[:, None]) < .4
            road = (hit & np.isin(lm, PAVED)).any(1)
            loose += int((~hit.any(1)).sum())
            cell = (r + r0) * Z.shape[1] + c + c0
            low = hit.any(1) & ~road & (d <= -DEEP)
            deep.append(np.stack([cell[low], p[low]]))
            ok = hit.any(1) & (road | (d > -DEEP))
            cell = cell[ok]
            o = np.lexsort((p[ok], cell))
            cell, first = np.unique(cell[o], return_index=True)
            cells.append(cell)
            heights.append(p[ok][o][first])
    none = np.zeros(0)
    return np.concatenate(cells + [none.astype(int)]), np.concatenate(heights + [none]), loose, np.concatenate(deep + [np.zeros((2, 0))], 1)


def main(land, stream, lists, layers, vise, out):
    t0 = time.time()
    q = np.load(land)
    z, x0, y0 = q['z'].astype('<f4'), int(q['x0']), int(q['y0'])
    flat = out[:-4] + '_z.npy'
    np.save(flat, z)
    sys.path.insert(0, vise + '/stream-prop')
    import rhash
    jobs = []
    for name, folder in (('10_ls_city', 'lscity'), ('11_ls_rest', 'lsrest'), ('05_ls_bridge', 'lsbridge')):
        where = {}
        for p in json.load(open(f'{lists}/{name}.json'))['props']:
            if p['name'][:3] in ('lsc', 'lse', 'lsb'):     # whatever its `solid` says: a cell's collision lies in only one of its files
                where[p['name']] = where[rhash.joaat(p['name'])] = np.array([p['x'], p['y'], p['z']])
        jobs += [(f'{stream}/{folder}/{f}', where) for f in sorted(os.listdir(f'{stream}/{folder}')) if f.endswith(('.zdr', '.zdd'))]
    floor = np.full(z.size, np.inf, '<f4')
    loose, deep = 0, []
    with ProcessPoolExecutor(6, initializer=start, initargs=(flat, x0, y0, layers, vise)) as ex:
        for cell, p, n, d in ex.map(surfaces, jobs, chunksize=16):
            floor[cell] = np.minimum(floor[cell], p)
            loose += n
            deep.append(d)
    floor = floor.reshape(z.shape)
    deep = np.concatenate(deep, 1)
    deep = deep[:, np.lexsort((deep[1], deep[0]))]
    cell, first = np.unique(deep[0].astype(int), return_index=True)
    print('deeper hillside that goes on from a surface:', spread(floor, cell, deep[1][first].astype('<f4')), 'of', len(cell), 'm2')
    print(round(time.time() - t0), 's', len(jobs), 'files,', int(np.isfinite(floor).sum()), 'm2 of surface at the land; points drawn but not solid, left alone:', loose, flush=True)
    new = np.empty_like(z)
    e, w = 8, 1024
    before = after = 0
    for r in range(0, z.shape[0], w):
        a, b = max(r - e, 0), min(r + w + e, z.shape[0])
        got = lower(z[a:b], floor[a:b])
        new[r:r + w] = got[r - a:r - a + w]
        on = np.isfinite(floor[a:b])
        before += int((on & (drawn_land(z[a:b]) > floor[a:b] + .03)).sum())
        after += int((on & (drawn_land(got) > floor[a:b] + .03)).sum())
    np.savez(out, z=new, kind=q['kind'], x0=x0, y0=y0)
    np.save(out[:-4] + '_floor.npy', floor)
    print(round(time.time() - t0), 's', 'surface with land over it, m2: before', before, 'after', after, '; land lowered', int((new < z - .01).sum()), 'm2, most', float((z - new).max()))


if __name__ == '__main__':
    main(*sys.argv[1:])

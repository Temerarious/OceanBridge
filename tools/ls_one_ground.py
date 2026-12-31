"""Leaves the open ground to the land alone: where the old map's own ground lies on the land, it is no longer drawn a second time.

The old ground came in pieces with one picture each: hard edges between grass and soil, dark slits where two layers cross, and holes
where the land had been pressed down below it. The land mixes its grounds softly. Triangle by triangle, open ground that follows the
original ground is taken out, and the land gets its true height there; it still stays under roads, floors, cliffs and all else that is drawn.

usage: ls_one_ground.py <folder of pieces> <matches.pkl> <VISE scripts> <original ground .npz> <land .npz> <floor .npy of ls_clear_ground.py>
                        <out .npz> <keep the old files in> <x0 y0 x1 y1 (map), or all> [write]"""
import os
import pickle
import re
import shutil
import struct
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ls_clear_ground import points, reach  # noqa: E402
from ls_standins import COVERS, parts_of, raised  # noqa: E402

OPEN = {0x4DBD264EF25F1F6B, 0x2677B523704E9EFA, 0x5F4F90797712B5D3, 0x1DE9B2B6FDED084B, 0x816DBF5DE57113EF}     # the game's own soils and grasses
NAMES = re.compile(r'grass|scrub|soil|dirt|hills|moss|mud|sand|veg|gravel|earth|mntridge|lakebed|scree|shalerock')               # the same among old pictures
NOT = re.compile(r'rock_|_rock|cliff|rail|road|bridge|storm|marking|pavement|sidewalk|court|pitch|golf|track|path|wall|_a$')
FOLLOWS, STEEP = 1.2, .3                                       # metres from the original ground, across the slope; upward part of the direction it faces


def open_ground(picture, name):
    return not NOT.search(name) and (picture in OPEN or picture >> 52 == 0xFFF and bool(NAMES.search(name)))


def without(ib, gone):
    """a clustered index buffer in which the triangles `gone` are points"""
    flags, tris, _ = struct.unpack_from('<3I', ib, 0)
    if gone.all():
        return bytes(len(ib))
    at = 12 + 16 * (flags & (0xFFFF if flags & 0x40000000 else 0x7FFFFFFF))
    word = np.frombuffer(ib, '<u4', tris, at).copy()
    first = word & 0x7F
    word[gone] = ((word & ~np.uint32(0x1FFFFF)) | first | first << 7 | first << 14)[gone]
    return bytes(ib[:at]) + word.tobytes() + bytes(ib[at + 4 * tris:])


def start(vise, folder, matches, true, x0, y0, box, keep, write):
    global ZDR, D, FOLDER, FILES, TRUE, X0, Y0, BOX, KEEP, WRITE
    import ls_drawn as D
    import ls_rage9 as L
    _, ZDR = L.tools(vise)
    FOLDER, X0, Y0, BOX, KEEP, WRITE = folder, x0, y0, box, keep, write
    FILES, TRUE = pickle.load(open(matches, 'rb'))['files'], np.load(true, mmap_mode='r')


def cells(p):
    i, j = np.rint(p[:, 1] - Y0).astype(np.int64), np.rint(p[:, 0] - X0).astype(np.int64)
    ok = (i >= 0) & (j >= 0) & (i < TRUE.shape[0]) & (j < TRUE.shape[1])
    return i, j, ok


def one(f):
    """(cells whose ground goes, cells with something else drawn at the ground, its lowest height there, triangles taken out, area)"""
    none = np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, 'f4'), 0, 0.0
    groups = FILES[f]
    places = [p for p, _ in groups if p is not None]
    if not places or (BOX and not any(BOX[0] - 300 < p[0] < BOX[2] + 300 and BOX[1] - 300 < p[1] < BOX[3] + 300 for p in places)):
        return none
    raw = open(f'{KEEP}/{f}' if os.path.exists(f'{KEEP}/{f}') else f'{FOLDER}/{f}', 'rb').read()      # always from the file as it was
    r, parts = parts_of(ZDR, D, raw, f, groups)
    pictures = [p[0] for place, ps in groups if place is not None for p in ps]
    gfx, on, at, high, n, area = bytearray(r.gfx), [], [], [], 0, 0.0
    for (was, span, t), picture in zip(parts, pictures):
        name = max(was, key=was.get)[1] if was else ''
        gone = np.zeros(len(t), bool)
        if open_ground(picture, name):
            c = t.mean(1)
            i, j, ok = cells(c)
            far = np.full(len(t), np.inf)
            far[ok] = np.abs(c[ok, 2] - TRUE[i[ok], j[ok]])
            side = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
            size = np.linalg.norm(side, axis=1)
            up = side[:, 2] / np.maximum(size, 1e-9)
            gone = (far * up < FOLLOWS) & (far < 2 * COVERS) & (up > STEEP)
            if BOX:
                gone &= (c[:, 0] > BOX[0]) & (c[:, 0] < BOX[2]) & (c[:, 1] > BOX[1]) & (c[:, 1] < BOX[3])
        if gone.any():
            gfx[span] = without(bytes(r.gfx[span]), gone)
            n += int(gone.sum())
            area += float(size[gone].sum() / 2)
            i, j, ok = cells(points(t[gone], .9))                     # two metres are added round them later
            on.append(np.unique(i[ok] * TRUE.shape[1] + j[ok]))
        if not gone.all() and f.startswith('lse'):
            rest = t[~gone]
            c = rest.mean(1)
            i, j, ok = cells(c)
            wide = np.linalg.norm(rest - c[:, None], axis=2).max(1)
            close = np.zeros(len(rest), bool)
            close[ok] = np.abs(c[ok, 2] - TRUE[i[ok], j[ok]]) < COVERS + 2 * wide[ok]        # high walls and roofs have no say here
            if not close.any():
                continue
            p = points(rest[close], .6)
            i, j, ok = cells(p)
            i, j, z = i[ok], j[ok], p[ok, 2]
            near = np.abs(z - TRUE[i, j]) < COVERS
            at.append(i[near] * TRUE.shape[1] + j[near])
            high.append(z[near].astype('f4'))
    if at:
        at, high = np.concatenate(at), np.concatenate(high)
        o = np.lexsort((high, at))
        at, high = at[o], high[o]
        k = np.flatnonzero(np.r_[True, at[1:] != at[:-1]]) if len(at) else np.zeros(0, int)
        at, high = at[k], high[k]
    else:
        at, high = none[1], none[2]
    if n and WRITE:
        os.makedirs(KEEP, exist_ok=True)
        if not os.path.exists(f'{KEEP}/{f}'):
            shutil.copy2(f'{FOLDER}/{f}', f'{KEEP}/{f}')
        with open(f'{FOLDER}/{f}.tmp', 'wb') as o:
            o.write(raw[:16] + bytes(r.sys) + bytes(gfx))
        os.replace(f'{FOLDER}/{f}.tmp', f'{FOLDER}/{f}')
    return np.unique(np.concatenate(on)) if on else none[0], at, high, n, area


def main(folder, matches, vise, original, land, floor, out, keep, *more):
    write = 'write' in more
    box = None if more[0] == 'all' else [float(v) for v in more[:4]]
    q, old = np.load(land), np.load(original)
    z, true, x0, y0 = q['z'], old['z'], int(q['x0']), int(q['y0'])
    assert z.shape == true.shape and (x0, y0) == (int(old['x0']), int(old['y0']))
    flat = out[:-4] + '_true.npy'
    np.save(flat, true)
    names = sorted(f for f in pickle.load(open(matches, 'rb'))['files'] if f[:3] in ('lse', 'lsh'))
    on, drawn, n, area, files = np.zeros(z.size, bool), np.load(floor).reshape(-1).astype('f4'), 0, 0.0, 0
    with ProcessPoolExecutor(6, initializer=start, initargs=(vise, folder, matches, flat, x0, y0, box, keep, write)) as ex:
        for a, b, h, k, m in ex.map(one, names, chunksize=8):
            on[a] = True
            drawn[b] = np.minimum(drawn[b], h)
            n, area, files = n + k, area + m, files + (k > 0)
    os.remove(flat)
    on, drawn = on.reshape(z.shape), drawn.reshape(z.shape)
    new, e, w = z.copy(), 16, 1024
    for r in range(0, z.shape[0], w):
        a, b = max(r - e, 0), min(r + w + e, z.shape[0])
        if on[a:b].any():
            new[r:r + w] = raised(z[a:b], true[a:b], reach(on[a:b], 2, np.maximum), drawn[a:b])[r - a:r - a + w]
    d = new - z
    print(files, 'files,', n, 'triangles,', round(area), 'm2 of old ground', 'taken out;' if write else '(nothing written);', int(on.sum()), 'm2 of map; land rises there by',
          np.percentile(d[on], [10, 50, 90, 99]).round(2), 'm; land is changed on', int((np.abs(d) > .01).sum()), 'm2')
    np.savez(out, z=new, **{k: q[k] for k in q.files if k != 'z'})


if __name__ == '__main__':
    main(*sys.argv[1:])

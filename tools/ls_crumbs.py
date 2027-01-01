"""Takes away what is left of see-through layers after ls_loose_overlays.py: single triangles of a layer that is nearly all gone.

That tool judges triangle by triangle, so a corner that showed a little more than the rest stays behind as a bright scrap on the road.
Here each connected piece of a layer is looked at as a whole: when at least GONE of it was taken out, the rest goes too, where a
surface of another part lies right under it. Pictures with painted lines are left alone.

usage: ls_crumbs.py <settings.json of ls_soft_ground.py> <files as they were before the layers were taken off> <keep the old files in> [write] [jobs=5]"""
import collections
import json
import os
import re
import shutil
import struct
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ls_loose_overlays as L  # noqa: E402
GONE = .7                                       # of a piece's surface


def islands(t):
    """number of the connected piece each triangle belongs to (triangles that share a corner)"""
    _, at = np.unique(np.rint(t.reshape(-1, 3) / .004).astype(np.int64), axis=0, return_inverse=True)
    at = at.reshape(-1, 3)
    to = np.arange(at.max() + 1)
    while True:
        low = to[at].min(1)
        new = to.copy()
        np.minimum.at(new, at.reshape(-1), np.repeat(low, 3))
        new = new[new]
        if (new == to).all():
            return to[at[:, 0]]
        to = new


def crumbs(first, now):
    """which triangles of `now` are the rest of a piece of `first` that is nearly all gone; both n x 3 x 3 in the same order"""
    size = lambda t: np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) / 2
    was, left = size(first), size(now)
    of = islands(first)
    whole, rest = np.bincount(of, was), np.bincount(of, left)
    return (left > 1e-6) & (rest < (1 - GONE) * whole)[of]


def start(settings, first, keep, write):
    import ls_soft_ground as G
    global FIRST, KEEP
    G.start(json.load(open(settings)), write)
    FIRST, KEEP = first, keep
    G.A['keep_in'] = G.A['pieces']             # work on the files as they are now


def one(files):
    """({(file, old picture): square metres}, triangles) of one tile"""
    import ls_soft_ground as G
    from ls_one_ground import without
    loaded = {}
    for f in files:
        raw, r, parts = G.corners_of(f)
        loaded[f] = raw, r, parts
    todo = []
    for f in files:
        if not os.path.exists(f'{FIRST}/{f}'):
            continue
        here, G.A['keep_in'] = G.A['pieces'], FIRST                      # the names belong to the file as it was
        try:
            names = {s.start: w for w, s, _ in G.corners_of(f)[2]}
        finally:
            G.A['keep_in'] = here
        old = open(f'{FIRST}/{f}', 'rb').read()
        o = G.ZDR.Resource(old[16:], struct.unpack_from('<I', old, 8)[0] & 0x7FFFFFF0)
        raw, r, parts = loaded[f]
        for _, span, t in parts:
            was = names.get(span.start)
            if not was or any(L.LINED.search(n) for _, n in was):
                continue
            a, b = bytes(o.gfx[span]), bytes(r.gfx[span])
            if a == b:
                continue
            ix = G.D.corners(a)
            n = G.D.corners(b)
            if len(ix) != len(n) or len(n) != len(t):
                continue
            points = np.zeros((max(ix.max(), n.max()) + 1, 3))
            points[n.reshape(-1)] = t.reshape(-1, 3)
            known = np.zeros(len(points), bool)
            known[n.reshape(-1)] = True
            if not known[ix].all():                 # corners that no triangle uses any more: read them from the old file
                points = corners_before(G, o, span, points, known, f.endswith('.zdd'))
                if points is None:
                    continue
            go = crumbs(points[ix], t)
            if go.any():
                todo.append((f, span, t, go, max(was, key=was.get)[1]))
    if not todo:
        return {}, 0
    gone = {(f, s.start): go for f, s, _, go, _ in todo}
    rest = []
    for f, (_, _, parts) in loaded.items():
        for _, s, t in parts:
            real = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) > 1e-6
            rest.append(t[real & ~gone.get((f, s.start), np.zeros(len(t), bool))])
    own = np.concatenate([t[go].reshape(-1, 3) for _, _, t, go, _ in todo])
    near = G.over_places(np.concatenate(rest), own)
    out, tris, new = collections.Counter(), 0, {}
    if not len(near):
        return {}, 0
    finder = G.Finder(near)
    for f, span, t, go, name in todo:
        i = np.flatnonzero(go)
        i = i[L.lies_on(t[i], finder, np.ones(len(near), bool))]
        if not len(i):
            continue
        take = np.zeros(len(t), bool)
        take[i] = True
        gfx = new.setdefault(f, bytearray(loaded[f][1].gfx))
        gfx[span] = without(bytes(loaded[f][1].gfx[span]), take)
        out[f, name] += float(np.linalg.norm(np.cross(t[i, 1] - t[i, 0], t[i, 2] - t[i, 0]), axis=1).sum() / 2)
        tris += len(i)
    for f, gfx in new.items() if G.WRITE else ():
        path = f'{G.A["pieces"]}/{f}'
        os.makedirs(KEEP, exist_ok=True)
        if not os.path.exists(f'{KEEP}/{f}'):
            shutil.copy2(path, f'{KEEP}/{f}')
        with open(path + '.tmp', 'wb') as h:
            h.write(loaded[f][0][:16] + bytes(loaded[f][1].sys) + bytes(gfx))
        os.replace(path + '.tmp', path)
    return dict(out), tris


def corners_before(G, o, span, points, known, packed):
    """places of all points of the part at `span`, moved to where the known ones stand"""
    for p in [o.sp(o.sp(0x30) + 8 * i) for i in range(struct.unpack_from('<H', o.sys, 0x38)[0])] if packed else [0]:
        for m in next((l for l in G.ZDR.Drawable(o, p).lods if l), []):
            for g in m.geometries:
                if g.ib.data == span.start:
                    v = G.D.positions(o.gfx, g.vb.data, G.D._vertices(g), next(s[1] for s in g.slots if s[0] == 0))
                    k = np.flatnonzero(known)
                    return v + np.median(points[k] - v[k], 0) if len(k) else None
    return None


def tile(f):
    return re.sub(r'^obg_', '', f).split('_')[:3]


def main(settings, first, keep, *more):
    jobs = next((int(m[5:]) for m in more if m.startswith('jobs=')), 5)
    import ls_soft_ground as G
    G.start(json.load(open(settings)), False)
    by = collections.defaultdict(list)
    for f in sorted(G.FILES):
        by[tuple(tile(f))].append(f)
    some = [v for v in by.values() if any(os.path.exists(f'{first}/{f}') for f in v)]
    total, files, tris = collections.Counter(), set(), 0
    with ProcessPoolExecutor(jobs, initializer=start, initargs=(settings, first, keep, 'write' in more)) as ex:
        for got, n in ex.map(one, some):
            tris += n
            for (f, name), v in got.items():
                total[name] += v
                files.add(f)
    print(len(some), 'tiles;', round(sum(total.values())), 'm2 of scraps in', tris, 'triangles,', len(files), 'files', 'written' if 'write' in more else 'not written')
    for name, v in total.most_common(25):
        print(f'{v:9.0f} m2 {name}')


if __name__ == '__main__':
    main(*sys.argv[1:])

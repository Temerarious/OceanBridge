"""Takes models out of the finished pieces that were only ever meant for reflections and shadows, and lie over the real thing.

usage: ls_no_standins.py <settings.json of ls_soft_ground.py> <folder for the files as they were> <model> [more models] [write] [near=<metres>] [ground=<list of the blended ground>,<its folder>[;<list of the land>,<its folder>]]

A surface goes only where another one lies close by, so no hole can open. Run it after ls_soft_ground.py, which starts from the kept files again.
The blended ground lies in files of its own: with ground= it counts as a surface too. A rough shell stands further off the real thing: near= says how far."""
import glob
import json
import os
import pickle
import shutil
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

SHIFT = -10850, 9090, 0      # from the old map to this one
NEAR = 1.0          # so close another surface must be


def middles(t):
    return t.mean(1), np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) / 2


def same(t, model, off=.05):
    """which triangles are the model's own: the same middle and the same size"""
    (c, a), (mc, ma) = middles(t), middles(model)
    cell = lambda q: np.floor(q / (2 * off)).astype(np.int64)
    code = lambda q: q[:, 0] * 73856093 ^ q[:, 1] * 19349663 ^ q[:, 2] * 83492791
    k = code(cell(mc))
    o = np.argsort(k)
    k, out, base = k[o], np.zeros(len(t), bool), cell(c)
    for d in np.ndindex(3, 3, 3):
        q = code(base + np.array(d) - 1)
        first, last = np.searchsorted(k, q), np.searchsorted(k, q, 'right')
        for m in range(int((last - first).max()) if len(q) else 0):
            i = np.flatnonzero(first + m < last)
            j = o[first[i] + m]
            out[i[(np.linalg.norm(mc[j] - c[i], axis=1) < off) & (np.abs(ma[j] - a[i]) < .02 * a[i] + .01)]] = True
    return out


def covered(t, others, near=NEAR):
    """which triangles have another surface close to their middle"""
    c, n = t.mean(1), np.cross(others[:, 1] - others[:, 0], others[:, 2] - others[:, 0])
    size = np.linalg.norm(n, axis=1)
    others, n = others[size > 1e-6], (n / np.maximum(size, 1e-9)[:, None])[size > 1e-6]
    lo, hi, out = others.min(1) - near, others.max(1) + near, np.zeros(len(t), bool)
    for i, p in enumerate(c):
        k = np.flatnonzero(((lo <= p) & (hi >= p)).all(1))
        o, m = others[k], n[k]
        far = ((p - o[:, 0]) * m).sum(1)
        q, inside = p - far[:, None] * m, np.abs(far) <= near
        for e in range(3):
            inside &= (np.cross(o[:, (e + 1) % 3] - o[:, e], q - o[:, e]) * m).sum(1) >= -1e-3 * np.linalg.norm(o[:, (e + 1) % 3] - o[:, e], axis=1)
        out[i] = inside.any()
    return out


def blended(ground, lo, hi):
    """the triangles of the blended ground within a box"""
    import ls_drawn as D
    import ls_soft_ground as G
    listing, folder = ground.split(',')
    out = [np.zeros((0, 3, 3))]
    for q in json.load(open(listing))['props']:
        path, at = f'{folder}/{q["name"]}.zdr', np.array([q['x'], q['y'], q['z']], float)
        if not ((at[:2] > lo[:2] - 400) & (at[:2] < hi[:2] + 400)).all() or not os.path.exists(path):
            continue
        raw = open(path, 'rb').read()
        r = G.ZDR.Resource(raw[16:], struct.unpack_from('<I', raw, 8)[0] & 0x7FFFFFF0)
        for m in next((x for x in G.ZDR.Drawable(r, 0).lods if x), []):
            for g in m.geometries:
                place = next((x[1] for x in g.slots if x[0] == 0), None)
                t = D.corners(bytes(r.gfx[g.ib.data:g.ib.data + g.ib.count * g.ib.stride]))
                if place is not None and len(t):
                    t = (D.positions(r.gfx, g.vb.data, D._vertices(g), place) + at)[t]
                    out.append(t[((t.max(1) > lo) & (t.min(1) < hi)).all(1)])
    return np.concatenate(out)


def main(settings, keep, *more):
    import ls_soft_ground as G
    from ls_one_ground import without
    write, said, names = 'write' in more, dict(m.split('=', 1) for m in more if '=' in m), [m for m in more if m != 'write' and '=' not in m]
    near_by = float(said.get('near', NEAR))
    a = json.load(open(settings))
    a['keep_in'] = a['pieces']                      # the pieces as they are now, not as they were before the soft ground
    G.start(a, write)
    models = pickle.load(open(a['bounds'], 'rb'))
    at = {c['at']: c['files'] for c in G.cells(models, G.FILES, None)}
    placed = {s: p for f in glob.glob(a['blocks'] + '/blocks_c*.json') for v in json.load(open(f)).values() for s, _, p in v if s in names}
    for name in names:
        for _, p, _ in G.bound((name, placed[name])):
            own = np.concatenate([(v[0][:, :3].astype(float) @ G.turn(p).T + np.array(p[:3]) + np.array(SHIFT))[ix] for _, v, ix in G.YDR.load(f'{a["raw"]}/{name}.ydr')])
            lo, hi = own.reshape(-1, 3).min(0) - 2 - near_by, own.reshape(-1, 3).max(0) + 2 + near_by
            near = {f for i in range(int(lo[0] // G.CELL) - 1, int(hi[0] // G.CELL) + 2) for k in range(int(lo[1] // G.CELL) - 1, int(hi[1] // G.CELL) + 2) for f in at.get((i, k), [])}
            got, rest = [], []
            for f in sorted(near):
                raw, r, parts = G.corners_of(f)
                for _, span, t in parts:
                    q = same(t, own)
                    box = ((t.max(1) > lo) & (t.min(1) < hi)).all(1)
                    rest.append(t[box & ~q])
                    if q.any():
                        got.append((f, raw, r, span, t, q))
            if 'ground' in said:
                rest += [blended(x, lo, hi) for x in said['ground'].split(';')]
            rest, there, gone = np.concatenate(rest), 0.0, 0.0
            files = {}
            for f, raw, r, span, t, q in got:
                go = np.zeros(len(t), bool)
                go[q] = covered(t[q], rest, near_by)
                size = middles(t)[1]
                there, gone = there + size[q].sum(), gone + size[go].sum()
                gfx = files.setdefault(f, (raw, r, bytearray(r.gfx)))[2]
                gfx[span] = without(bytes(r.gfx[span]), go)
            print(name, 'installed', round(there), 'taken out', round(gone), 'left where nothing else lies', round(there - gone), sorted(files))
            for f, (raw, r, gfx) in files.items() if write else ():
                path = f'{a["pieces"]}/{f}'
                if not os.path.exists(f'{keep}/{f}'):
                    os.makedirs(keep, exist_ok=True)
                    shutil.copy2(path, f'{keep}/{f}')
                with open(path + '.tmp', 'wb') as h:
                    h.write(raw[:16] + bytes(r.sys) + bytes(gfx))
                os.replace(path + '.tmp', path)


if __name__ == '__main__':
    main(*sys.argv[1:])

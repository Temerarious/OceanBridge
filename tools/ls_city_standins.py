"""Takes the shapes out of the city that were only ever meant for reflections and shadows.

They are rough copies of ground and buildings. The old map never drew them; brought in like everything else they lie over, or far under, the real thing.

A triangle goes when it is one of a stand-in's own, and something real remains: a shape for reflections or shadows needs a real surface or land
straight above or below it, one whose name only says "proxy" needs a real surface within NEAR. Other stand-ins do not count as real.
Some stand-ins are exact copies of a real surface. Which copy is which cannot be told any more, so where a real model has the very same triangle both stay.

usage: ls_city_standins.py <settings.json> <matches.pkl> <folder for the files as they were> <land list>,<its folder> [write] [jobs=5]"""
import glob
import json
import os
import re
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

KIND = re.compile(r'prox|refl|shadow_?(only|mesh)')
LIGHT = re.compile('light|lproxy')
SURE = re.compile(r'shad|refl?|rfl|wtr|^id2_00_proxy')      # the name says what it was for
NEAR = 3.0


def standin(name):
    return bool(KIND.search(name)) and not LIGHT.search(name)


def over_or_under(points, t):
    """which points have a triangle straight above or below them"""
    out = np.zeros(len(points), bool)
    a, b = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
    d = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    k = np.abs(d) > 1e-6
    t, a, b, d = t[k], a[k], b[k], d[k]
    lo, hi = t[:, :, :2].min(1), t[:, :, :2].max(1)
    for i, p in enumerate(points):
        n = np.flatnonzero((lo[:, 0] <= p[0]) & (hi[:, 0] >= p[0]) & (lo[:, 1] <= p[1]) & (hi[:, 1] >= p[1]))
        w = p[:2] - t[n, 0, :2]
        u, v = (w[:, 0] * b[n, 1] - w[:, 1] * b[n, 0]) / d[n], (a[n, 0] * w[:, 1] - a[n, 1] * w[:, 0]) / d[n]
        out[i] = ((u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6)).any()
    return out


def start(settings, matches, land):
    global G, X, A, LAND, PLACES, MODELS
    import pickle

    import ls_no_standins as X
    import ls_soft_ground as G
    A = json.load(open(settings))
    A['keep_in'], A['matches'] = A['pieces'], matches
    G.start(A, False)
    LAND, PLACES = land, {}
    MODELS = [m for m in pickle.load(open(A['bounds'], 'rb')) if not KIND.search(m[0])]
    for f in glob.glob(A['blocks'] + '/blocks_*.json'):
        for v in json.load(open(f)).values():
            for s, _, p in v:
                if standin(s):
                    PLACES.setdefault(s, []).extend(q for q in p if q not in PLACES[s])


def model(name, places):
    path = f'{A["raw"]}/{name}.ydr'
    out = [np.zeros((0, 3, 3))]
    for p in places if os.path.exists(path) else ():
        size = [p[7], p[7], p[8]] if len(p) > 8 else 1
        out += [(v[0][:, :3].astype(float) * size @ G.turn(p).T + np.array(p[:3]) + np.array(X.SHIFT))[ix] for _, v, ix in G.YDR.load(path)]
    return np.concatenate(out)


def one(name):
    """(name, what became of it, {file: {part: triangles that go}})"""
    own = model(name, PLACES[name])
    if not len(own):
        return name, {}, {}
    lo, hi = own.reshape(-1, 3).min(0), own.reshape(-1, 3).max(0)
    box = lo[0], lo[1], hi[0], hi[1]
    twin = np.zeros(len(own), bool)
    for s, placed in G.reaching([m for m in MODELS if m[2][0] < box[2] and m[2][2] > box[0] and m[2][1] < box[3] and m[2][3] > box[1]], box):
        real = model(s, placed)
        if len(real):
            twin |= X.same(own, real)
    others = np.concatenate([own] + [model(s, p) for s, p in PLACES.items() if s != name])
    others = others[((others.max(1) > lo - 5) & (others.min(1) < hi + 5)).all(1)]
    real, mine = [X.blended(LAND, lo - 5, hi + 5)], []
    for f, g in G.FILES.items():
        reach = 300 if 'lsc_' in f else 900
        if not any(q is not None and lo[0] - reach < q[0] < hi[0] + reach and lo[1] - reach < q[1] < hi[1] + reach for q, _ in g):
            continue
        for _, span, t in G.corners_of(f)[2]:
            k = np.flatnonzero(((t.max(1)[:, :2] > lo[:2] - 5) & (t.min(1)[:, :2] < hi[:2] + 5)).all(1))
            if not len(k):
                continue
            q = X.same(t[k], own)
            if q.any():
                mine.append((f, span, len(t), k[q], t[k][q]))
            if 'lsc_' in f:
                real.append(t[k][~q & ~X.same(t[k], others)])
    real, n, go = np.concatenate(real), dict.fromkeys(('installed', 'gone', 'far gone', 'twin', 'nothing real'), 0.0), {}
    for f, span, many, k, t in mine:
        c, size = X.middles(t)
        same = X.same(t, own[twin]) if twin.any() else np.zeros(len(t), bool)
        ok = over_or_under(c, real) if SURE.search(name) else X.covered(t, real, NEAR)
        far = 'lsc_' not in f
        n['installed'] += 0 if far else size.sum()
        n['twin'] += 0 if far else size[same].sum()
        n['nothing real'] += 0 if far else size[~same & ~ok].sum()
        n['far gone' if far else 'gone'] += size[ok & ~same].sum()
        if (ok & ~same).any():
            go.setdefault(f, {}).setdefault((span.start, span.stop, many), []).append(k[ok & ~same])
    return name, {a: round(float(b)) for a, b in n.items()}, go


def main(settings, matches, keep, land, *more):
    from ls_one_ground import without
    jobs = int(dict(m.split('=') for m in more if '=' in m).get('jobs', 5))
    start(settings, matches, land)
    total, marks = {}, {}
    with ProcessPoolExecutor(jobs, initializer=start, initargs=(settings, matches, land)) as ex:
        for name, n, go in ex.map(one, sorted(PLACES)):
            if any(n.values()):
                print(name, n, flush=True)
            for a, b in n.items():
                total[a] = total.get(a, 0) + b
            for f, parts in go.items():
                for part, k in parts.items():
                    marks.setdefault(f, {}).setdefault(part, []).extend(k)
    print('in all', total, len(marks), 'files', sum(len(set(np.concatenate(k).tolist())) for p in marks.values() for k in p.values()), 'triangles', flush=True)
    for f, parts in marks.items() if 'write' in more else ():
        raw, r, now = G.corners_of(f)
        gfx, there = bytearray(r.gfx), {(s.start, s.stop, len(t)): s for _, s, t in now}
        for part, k in parts.items():
            off = np.zeros(part[2], bool)
            off[np.concatenate(k)] = True
            gfx[there[part]] = without(bytes(gfx[there[part]]), off)
        path, old = f'{A["pieces"]}/{f}', f'{keep}/{f}'
        if not os.path.exists(old):
            os.makedirs(keep, exist_ok=True)
            shutil.copy2(path, old)
        new = raw[:16] + bytes(r.sys) + bytes(gfx)
        if len(new) != len(raw):
            raise ValueError(f + ' changed its length')
        with open(path + '.tmp', 'wb') as h:
            h.write(new)
        os.replace(path + '.tmp', path)


if __name__ == '__main__':
    main(*sys.argv[1:])

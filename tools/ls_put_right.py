"""Puts pieces back where their shapes belong, if the list gives them another place than the one they were cut out at.

usage: ls_put_right.py <soft.json> <other folders of original models, with commas> <list.json> <old matches.pkl> <new matches.pkl> <backup of the list> [write] [cell ...]
A conversion may cut a cell into other pieces than the one before. If only its files are copied and not its list, every piece stands
some metres off: the ground is torn and nothing carries the player. Corners of a piece and of the original lie a whole number of
metres apart then, always the same number; that is measured, near and far versions alike. The names of the old pictures are looked up
again at the right place. Without cells it checks all of them and changes nothing."""
import collections
import glob
import json
import os
import pickle
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
REACH, TRIED = 48, 3000                             # metres; corners of a piece that are compared
KNOWN = .3                                          # of a part has to lie in named surfaces: a thing that only touches the ground is no ground
SURE, CLEAR = .015, 4                               # share of them that has to agree (much of a piece may be models that are not at hand),
                                                    # and how many times as many as on any other shift


def corners(t):
    return np.unique(np.rint(t.reshape(-1, 3) * 100) / 100, axis=0)


def shift(piece, original, reach=REACH):
    """((x, y, z) in whole metres by which a piece has to move to lie on the original, share of its corners that agree), or (None, share)"""
    p, o = corners(piece), corners(original)
    if not len(p) or not len(o):
        return None, 0.0
    p = p[np.random.default_rng(1).permutation(len(p))[:TRIED]]
    # whole metres apart means the same decimals: only such corners are compared
    c, w = np.rint(p * 100).astype(np.int64), np.rint(o * 100).astype(np.int64)
    dec = (w % 100) @ (10000, 100, 1)
    order = np.argsort(dec)
    dec, w, votes = dec[order], w[order], []
    for e in np.ndindex(3, 3, 3):                       # a hundredth more or less from rounding
        q = c + np.array(e) - 1
        k = (q % 100) @ (10000, 100, 1)
        a, b = np.searchsorted(dec, k), np.searchsorted(dec, k, 'right')
        who = np.repeat(np.arange(len(k)), b - a)
        d = (w[np.arange(len(who)) - np.repeat(np.cumsum(b - a) - (b - a), b - a) + np.repeat(a, b - a)] - q[who]) // 100
        near = (np.abs(d) < reach).all(1)
        votes.append(np.column_stack([who[near], d[near]]))
    votes = np.unique(np.concatenate(votes), axis=0)[:, 1:]         # a corner has one vote for each shift
    u, n = np.unique(votes, axis=0, return_counts=True)
    if not len(u):
        return None, 0.0
    i = np.argsort(-n)
    other = max((n[k] for k in i[1:12] if np.abs(u[k] - u[i[0]]).max() > 1), default=0)
    share = n[i[0]] / len(p)
    return (tuple(int(v) for v in u[i[0]]) if share >= SURE and n[i[0]] >= CLEAR * other else None), float(share)


def names_at(t, finder, names, off=.02):
    """{(name, name): area} of the original surfaces that the triangles lie in"""
    a = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) / 2
    k, _ = finder.on(t.mean(1), off)
    out = collections.Counter()
    u, at = np.unique(k, return_inverse=True)
    for i, v in zip(u, np.bincount(at, a)):
        if i >= 0 and names[i]:
            out[names[i], names[i]] += float(v)
    return dict(out) if sum(out.values()) >= KNOWN * a.sum() else {}


def originals(at):
    """(corners of the original surfaces in and round a cell, name of the picture of each)"""
    import ls_soft_ground as G
    x, y = (v * G.CELL for v in at)
    T, N = [np.zeros((0, 3, 3))], []
    for s, places in PLACES.items():
        for pl in places:
            px, py = pl[0] - 10850, pl[1] + 9090
            f = FOUND.get(s)
            if not f or not (x - 700 < px < x + G.CELL + 700 and y - 700 < py < y + G.CELL + 700):
                continue
            R, to, sh_ = G.turn(pl), np.array(pl[:3]) + [-10850, 9090, 0], G.SH.get(s)
            try:
                geo = G.YDR.load(f)
            except Exception:
                continue
            for sh, V, ix in geo:
                t = (V[0][:, :3].astype(float) * ([pl[7], pl[7], pl[8]] if len(pl) > 8 else 1) @ R.T + to)[ix]
                t = t[((t.max(1)[:, :2] > (x - 30, y - 30)) & (t.min(1)[:, :2] < (x + G.CELL + 30, y + G.CELL + 30))).all(1)]
                r = sh_[sh][1] if sh_ and sh < len(sh_) else {}
                T.append(t)
                N += [r.get('diffusesampler') or r.get('texturesampler_layer0') or ''] * len(t)
    return np.concatenate(T), N


def one(job):
    """[(file, number in the record, shift, share, new rows of the record or None)]"""
    import ls_soft_ground as G
    name, at, files, fix = job
    o, names = originals(at)
    out, finder = [], None
    for f in files:
        try:
            parts = iter(G.corners_of(f)[2])
        except Exception as e:
            print('unreadable', f, repr(e)[:80], flush=True)
            continue
        for n, (place, rows) in enumerate(G.FILES[f]):
            if place is None:
                continue
            ts = [p[2] for _, p in zip(rows, parts)]                    # parts emptied by an earlier step are not among them
            assert not fix or len(ts) == len(rows), f'{f}: the record does not fit'
            d, share = shift(np.concatenate(ts), o) if ts else (None, 0.0)
            new = None
            if fix and d is not None:
                finder = finder or G.Finder(o)
                new = [(k, names_at(t + d, finder, names), a) for (k, _, a), t in zip(rows, ts)]
            out.append((f, n, d, share, new))
    return out


def init(a, more):
    global PLACES, FOUND
    import ls_soft_ground as G
    G.start(a, False)
    FOUND = {os.path.basename(f)[:-4]: f for d in (*more.split(','), a['raw']) for f in glob.glob(f'{d}/*.ydr')}
    PLACES = collections.defaultdict(list)
    for f in glob.glob(a['blocks'] + '/blocks_*.json'):
        for models in json.load(open(f)).values():
            for s, _, pl in models:
                PLACES[s] += pl


def main(settings, more, where, old, new, backup, *rest):
    import ls_soft_ground as G
    a, write, only = json.load(open(settings)), 'write' in rest, {v for v in rest if v != 'write'}
    a['matches'] = old
    init(a, more)
    cells = {c['name']: c for c in G.cells(pickle.load(open(a['bounds'], 'rb')), G.FILES, None) if c['files'] and (not only or c['name'] in only)}
    jobs = [(n, c['at'], c['files'] + sorted(f for f in G.FILES if f.startswith(n.replace('lse', 'lsh') + '_')), bool(only)) for n, c in cells.items()]
    with ProcessPoolExecutor(8, initializer=init, initargs=(a, more)) as ex:
        found = [r for q in ex.map(one, jobs) for r in q]
    sure = [r for r in found if r[2] is not None]
    off = [r for r in sure if any(r[2])]
    print(len(jobs), 'cells,', len(found), 'pieces;', len(sure), 'measured,', len(off), 'stand elsewhere')
    for f, n, d, share, _ in found if only else off:
        print('  ', f, n, d, f'{share:.0%}')
    if not write or not only:
        return
    lost = [r[0] for r in found if r[2] is None]
    assert not lost, f'not sure where these belong: {lost}'
    os.makedirs(backup, exist_ok=True)
    kept = f'{backup}/{os.path.basename(where)}'
    assert not os.path.exists(kept), f'{kept} is there already'
    shutil.copy2(where, kept)
    doc = json.load(open(where))
    by = {p['name']: p for p in doc['props']}
    for f, n, d, _, rows in found:
        assert n == 0 and len(G.FILES[f]) == 1, f
        p, place = by[f[:-4]], G.FILES[f][0][0]
        assert np.allclose((p['x'], p['y'], p['z']), place, atol=.01), f
        p['x'], p['y'], p['z'] = (float(u + v) for u, v in zip(place, d))
        p['solid'] = int(f.endswith('.zdr'))
        G.FILES[f] = [(tuple(float(u + v) for u, v in zip(place, d)), rows)]
    json.dump(doc, open(where + '.new', 'w'), indent=1)
    os.replace(where + '.new', where)
    m = pickle.load(open(old, 'rb'))
    m['files'] = G.FILES
    pickle.dump(m, open(new, 'wb'))
    print('written;', len(found), 'pieces')


if __name__ == '__main__':
    main(*sys.argv[1:])

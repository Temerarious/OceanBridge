"""Takes see-through layers out of the finished pieces where they are drawn as hard slabs right on top of the real surface.

usage: ls_loose_overlays.py <settings.json of ls_soft_ground.py> <classes.json: old picture -> soft, track, lift, cut> <ground-paint.json>
                            <folder for the files as they were> [x0 y0 x1 y1] [write]

First of all by what the original says: a layer that lies at the very same place and that one could hardly see there (FAINT) goes, whatever its
picture is; one that covered what is below it stays. Where the picture has a mask of its own, its name decides:
stains, damage and the worn edges of roads once faded into the road below them. Without their mask they are dark or bright shards.
A triangle goes only where a real surface lies right under all of it, so no hole can open. A track goes only where that surface is
paved: on bare earth it is the road itself. Painted markings (lift), everything cut out (cut) and every picture that has a painted
line or the edge of a road in it (KEEP_PICTURE) stay.
With `"city": 1` in the settings it takes the tiles of the city (lsc_XX_YY) one by one; there the picture's name decides nothing, only what the original showed.
Run it after ls_soft_ground.py and ls_no_standins.py, which start from the kept files again."""
import json
import os
import pickle
import re
import shutil
import struct
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
DEEP = (.0, .02), (-.03, .015), (-.06, .015), (-.09, .015), (-.12, .015)      # metres below the layer, and how exactly
SPOTS = np.array([(1, 1, 1), (2.8, .1, .1), (.1, 2.8, .1), (.1, .1, 2.8), (1.45, 1.45, .1), (.1, 1.45, 1.45), (1.45, .1, 1.45)]) / 3
KEEP_PICTURE = re.compile(r'road[bc]_|sl_road_000[2-6]|freeway|townroad_0[36]|im_road_024|crossing|parking|marking|line|rail|kerb|alley|blend|dirt|gravel|sign|edge')
FAINT, SAME = .5, .0065                          # so much of a layer has to show for it to stay; metres: so exactly it is the same surface
LINED = re.compile(r'roadb_00(0[4-7]|1[01])|roadc_|freeway|im_road_024|crossing|parking|marking|line|sign')       # a painted line in the picture: it runs where the layer is
BARELY = .3                                     # strongest, so such a triangle goes only if no spot of it showed more than this
HUGE = 200                                      # metres: an original surface longer than this is a stand-in for far away, no road
WIDE = 260                                      # metres
FLAT = .8                                       # how far a layer may lean


def class_of(was, classes):
    """soft or track if nearly all of a part is a see-through layer, else None"""
    by, most = {}, sum(was.values())
    for (k, name), v in was.items():
        if v > .01 * most and KEEP_PICTURE.search(name):
            return None
        c = classes.get(k) or classes.get(name)
        by[c] = by.get(c, 0.0) + v
    whole = sum(by.values())
    if whole <= 0 or by.get('soft', 0) + by.get('track', 0) < .95 * whole:
        return None
    return 'track' if by.get('track', 0) > .05 * whole else 'soft'


def lies_on(t, finder, good):
    """which triangles have a surface that is `good` right under every spot of them"""
    out = np.ones(len(t), bool)
    for w in SPOTS:
        i = np.flatnonzero(out)
        if not len(i):
            break
        p, there = (t[i] * w[None, :, None]).sum(1), np.zeros(len(i), bool)
        for down, off in DEEP:
            k, _ = finder.on(p + [0, 0, down], off)
            there |= (k >= 0) & good[np.maximum(k, 0)]
        out[i] = there
    return out


def showing(p, layers, alpha, solid):
    """how much of a see-through layer showed at each place in the original: 2 where no layer lies there, or a solid surface fits as well"""
    out = np.full(len(p), 2.0)
    k, d = layers.on(p, SAME)
    i = np.flatnonzero(k >= 0)
    if len(i):
        s, e = solid.on(p[i], SAME)
        i = i[(s < 0) | (d[i] < e - 5e-4)]
        t, x = layers.t[k[i]], p[i]
        u, v, w = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0], x - t[:, 0]
        uu, uv, vv, wu, wv = (np.einsum('ij,ij->i', a, b) for a, b in ((u, u), (u, v), (v, v), (w, u), (w, v)))
        det = np.maximum(uu * vv - uv * uv, 1e-12)
        b, c = np.clip((vv * wu - uv * wv) / det, 0, 1), np.clip((uu * wv - uv * wu) / det, 0, 1)
        a = alpha[k[i]]
        out[i] = np.clip(a[:, 0] * (1 - b - c) + a[:, 1] * b + a[:, 2] * c, 0, 1)
    return out


def hardly(a, there, was):
    """which triangles one could hardly see; a: how much showed (spots x triangles) where `there`"""
    weak = (a * there).max(0) < BARELY if any(LINED.search(m) for _, m in was) else (a * there).sum(0) < FAINT * there.sum(0)
    return (there.sum(0) >= 3) & weak


def tiles(models, files, box=None):
    """[{name, files, all: models that reach it, box}] for the city: its tiles have a grid of their own, a piece reaches at most WIDE from its place"""
    by = {}
    for f in sorted(files):
        m = re.match(r'(?:obg_)?(lsc_m?\d+_m?\d+)_', f)
        if m and any(at is not None for at, _ in files[f]):
            by.setdefault(m[1], []).append(f)
    out = []
    for name, fs in by.items():
        p = np.array([at[:2] for f in fs for at, _ in files[f] if at is not None])
        b = (*(p.min(0) - WIDE), *(p.max(0) + WIDE))
        mid = p.mean(0)
        if not box or (box[0] <= mid[0] <= box[2] and box[1] <= mid[1] <= box[3]):
            out.append(dict(name=name, files=fs, box=b, all=[m for m in models if m[2][0] < b[2] and m[2][2] > b[0] and m[2][1] < b[3] and m[2][3] > b[1]]))
    return out


def layers_of(cell):
    """(see-through layers of the original in and round a cell, how much of them shows at their corners, its solid surfaces)"""
    import ls_soft_ground as G
    if 'box' in cell:
        box = cell['box']
    else:
        x, y = (v * G.CELL for v in cell['at'])
        box = x - 60, y - 60, x + G.CELL + 60, y + G.CELL + 60
    T, C, S = [np.zeros((0, 3, 3))], [np.zeros((0, 3))], [np.zeros((0, 3, 3))]
    for s, (place,) in G.reaching(cell['all'], box):
        f = f'{G.A["raw"]}/{s}.ydr'
        if s not in G.SH or not os.path.exists(f):
            continue
        R, at = G.turn(place), np.array(place[:3]) + [-10850, 9090, 0]
        for sh, V, ix in G.YDR.load(f):
            t = (V[0][:, :3].astype(float) * ([place[7], place[7], place[8]] if len(place) > 8 else 1) @ R.T + at)[ix]
            n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
            z = np.linalg.norm(n, axis=1)
            ok = (z > 1e-6) & (np.ptp(t, axis=1).max(1) < HUGE) & (np.abs(n[:, 2]) > .7 * z) & ((t.max(1) > (*box[:2], -1e9)) & (t.min(1) < (*box[2:], 1e9))).all(1)
            if G.SH[s][sh][0] in G.OVERLAYS and 4 in V:
                T.append(t[ok]), C.append(V[4][:, 3][ix[ok]] / 255.0)
            else:
                S.append(t[ok])
    return np.concatenate(T), np.concatenate(C), np.concatenate(S)


def parts_now(f):
    """a piece as it is now, but with the names from the piece as it first was: parts that were emptied since would shift them"""
    import ls_soft_ground as G
    raw, r, now = G.corners_of(f)
    first, G.A['keep_in'] = G.A['pieces'], FIRST
    try:
        names = {span.start: was for was, span, _ in G.corners_of(f)[2]}
    finally:
        G.A['keep_in'] = first
    return raw, r, [(names[span.start], span, t) for _, span, t in now]


def soft_pieces(name):
    """(triangles, whether each is mostly paved) of the blended ground of a cell"""
    import ls_soft_ground as G
    T, P = [np.zeros((0, 3, 3))], [np.zeros(0, bool)]
    for p in SOFT.get(name, ()):
        raw = open(f'{G.A["stream"]}/{p["name"]}.zdr', 'rb').read() if os.path.exists(f'{G.A["stream"]}/{p["name"]}.zdr') else open(f'{G.A["out"]}/{p["name"]}.zdr', 'rb').read()
        r = G.ZDR.Resource(raw[16:], struct.unpack_from('<I', raw, 8)[0] & 0x7FFFFFF0)
        g = next(x for x in G.ZDR.Drawable(r, 0).lods if x)[0].geometries[0]
        at = {s[0]: s[1] for s in g.slots}
        pos = G.D.positions(r.gfx, g.vb.data, G.D._vertices(g), at[0]) + [p['x'], p['y'], p['z']]
        t = G.D.corners(bytes(r.gfx[g.ib.data:g.ib.data + g.ib.count * g.ib.stride]))
        w = np.frombuffer(bytes(r.gfx[g.vb.data + at[25]:g.vb.data + at[25] + 4 * len(pos)]), np.uint8).reshape(-1, 4)[:, :3].astype(int)
        w = np.c_[w, 255 - w.sum(1)]
        use = [s for s in G.SOILS if s in SIGN and struct.pack('<Q', SIGN[s]) in raw]
        hard = w[:, [i for i, s in enumerate(use[:4]) if s in ('tarmac', 'concrete')]].sum(1) if len(use) == 4 else np.zeros(len(w))
        T.append(pos[t]), P.append(hard[t].mean(1) > 127)
    return np.concatenate(T), np.concatenate(P)


def start(settings, classes, paint, keep, write):
    global CLASS, SOFT, SIGN, KEEP, FIRST
    import ls_soft_ground as G
    import ls_soft_moulds as M
    a = json.load(open(settings))
    FIRST, a['keep_in'] = a['keep_in'], a['pieces']                  # the pieces as they are now
    G.start(a, write)
    CLASS, KEEP, SOFT = json.load(open(classes)), keep, {}
    for p in json.load(open(a['list']))['props']:
        SOFT.setdefault(p['name'].rsplit('_', 1)[0], []).append(p)
    SIGN = {k: int(v, 16) for k, v in M.PICK.items()}
    for k, v in json.load(open(paint))['soils'].items():
        SIGN[k] = int(v[0][0], 16) if isinstance(v[0][0], str) else int(v[0][0])


def one(cell):
    """(cell, area of the layers, area taken out, {file: triangles taken out}, {(kind, old picture): area taken out})"""
    import ls_soft_ground as G
    from ls_one_ground import without
    top, low, hard, files, city = [], [], [], {}, 'box' in cell
    loaded = [(f, *parts_now(f)) for f in cell['files']]
    if city:                                        # only what its pieces really cover: the tiles lie close together
        p = np.concatenate([t.reshape(-1, 3)[:, :2] for *_, parts in loaded for _, _, t in parts] or [np.zeros((1, 2))])
        cell = dict(cell, box=(*(p.min(0) - 1), *(p.max(0) + 1)))
    layer, alpha, solid = layers_of(cell)
    if city and len(layer):                         # a solid surface matters only where a layer lies
        q = np.einsum('sk,tkc->tsc', np.array([(a, b, 8 - a - b) for a in range(9) for b in range(9 - a)]) / 8, layer).reshape(-1, 3)
        solid = G.over_places(solid, q)
    layer, solid = G.Finder(layer), G.Finder(solid)
    for f, raw, r, parts in loaded:
        files[f] = raw, r, bytearray(r.gfx)
        for was, span, t in parts:
            n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
            size = np.linalg.norm(n, axis=1)
            real = size > 1e-6
            flat = real & (np.abs(n[:, 2]) > FLAT * size)
            faint = np.zeros(len(t), bool)
            i = np.flatnonzero(flat)
            painted = any((CLASS.get(k) or CLASS.get(m)) in ('lift', 'cut') and v > .01 * sum(was.values()) for (k, m), v in was.items())
            if len(i) and len(alpha) and not painted:
                i = i[showing(t[i].mean(1), layer, alpha, solid) <= 1]
                if len(i):
                    a = np.array([showing((t[i] * w[None, :, None]).sum(1), layer, alpha, solid) for w in SPOTS])
                    there_ = a <= 1                 # earlier steps joined triangles: what the layer covers of one speaks for it
                    faint[i] = hardly(a, there_, was)
            kind = class_of(was, CLASS) if was and not city else None
            name = max(was, key=was.get)[1] if was else '?'
            if faint.any():
                top.append((f, span, t, ('faint', name), faint, size / 2))
            if kind and (flat & ~faint).any():
                top.append((f, span, t, (kind, name), flat & ~faint, size / 2))
            rest = real & ~faint & (~flat if kind else True)
            low.append(t[rest])
            hard.append(np.full(int(rest.sum()), bool(was) and G.paved(name)))
    if not top:
        return cell['name'], 0.0, 0.0, {}, {}
    t, p = soft_pieces(cell['name'])
    low, hard = np.concatenate(low + [t]), np.concatenate(hard + [p])
    own = np.concatenate([x[2][x[4]].reshape(-1, 3) for x in top])
    which = np.broadcast_to(np.arange(len(low), dtype=float)[:, None, None], (len(low), 3, 1))
    near = G.over_places(np.concatenate([low, which], 2), own)          # the number of each goes along
    near, hard = near[:, :, :3], hard[near[:, 0, 3].astype(int)]
    finder, there, gone, count, names, out = G.Finder(near), 0.0, 0.0, {}, {}, {}
    for f, span, t, kind, sel, size in top:
        there += float(size[sel].sum())
        go = np.zeros(len(t), bool)
        if len(near):
            go[sel] = lies_on(t[sel], finder, hard if kind[0] == 'track' else np.ones(len(near), bool))
        if go.any():
            key = f, span.start
            out[key] = span, out[key][1] | go if key in out else go
            names[kind] = names.get(kind, 0.0) + float(size[go].sum())
            gone, count[f] = gone + float(size[go].sum()), count.get(f, 0) + int(go.sum())
    for (f, _), (span, go) in out.items():
        raw, r, gfx = files[f]
        gfx[span] = without(bytes(r.gfx[span]), go)
    for f in count if G.WRITE else ():
        raw, r, gfx = files[f]
        path = f'{G.A["pieces"]}/{f}'
        if not os.path.exists(f'{KEEP}/{f}'):
            os.makedirs(KEEP, exist_ok=True)
            shutil.copy2(path, f'{KEEP}/{f}')
        with open(path + '.tmp', 'wb') as h:
            h.write(raw[:16] + bytes(r.sys) + bytes(gfx))
        os.replace(path + '.tmp', path)
    return cell['name'], there, gone, count, names


def main(settings, classes, paint, keep, *more):
    import ls_soft_ground as G
    write, box = 'write' in more, [float(v) for v in more if v != 'write']
    start(settings, classes, paint, keep, write)
    make = tiles if G.A.get('city') else G.cells
    cells = [c for c in make(pickle.load(open(G.A['bounds'], 'rb')), G.FILES, box) if c['files']]
    there = gone = tris = files = 0
    all_ = {}
    with ProcessPoolExecutor(G.A.get('jobs', 6), initializer=start, initargs=(settings, classes, paint, keep, write)) as ex:
        for name, a, b, count, names in ex.map(one, cells, chunksize=2):
            for k, v in names.items():
                all_[k] = all_.get(k, 0.0) + v
            there, gone, tris, files = there + a, gone + b, tris + sum(count.values()), files + len(count)
            if len(cells) < 40:
                print(name, 'layers', round(a), 'm2, taken out', round(b), count)
    for (kind, name), v in sorted(all_.items(), key=lambda x: -x[1]):
        print(f'{v:9.0f} m2 {kind:5} {name}')
    print(len(cells), 'cells; layers', round(there), 'm2, taken out', round(gone), 'm2,', tris, 'triangles in', files, 'files', 'written' if write else 'not written')


if __name__ == '__main__':
    main(*sys.argv[1:])

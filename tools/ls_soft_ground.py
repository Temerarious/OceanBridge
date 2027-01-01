"""Gives the old map's blended ground its soft edges back, in the game's own ground material.

The old ground mixed up to four soils at every point, and laid tracks and worn earth over it that faded out at their rims. The first
conversion gave each triangle one picture: hard-edged patches, and overlays as solid shards. Here the ground is made again from the
original corners: every point carries its share of four of the game's own soils and the colour the old ground had there. Overlays are
mixed in instead of lying on top. What this replaces is taken out of the finished pieces, triangle by triangle.
Steep rock, roads, fields and all that is no soil stay as they are.

usage: ls_soft_ground.py <settings.json> <x0 y0 x1 y1 (map), more of them, or all> [write]
settings: raw (original models), shaders, blocks (folder), masks (folder of old pictures), colours, matches, pieces (folder), keep_in, bounds (made at the first run), tmp (a folder of its own, emptied), land (.npy), land_at, moulds, atlas, vise, donor_typ, out (folder), list (the new pack's .json), pictures (the loader's list of pictures: made anew at the end, since the game shows black or white where it was not told of a picture)"""
import collections
import ctypes
import functools
import glob
import itertools
import json
import os
import pickle
import re
import shutil
import struct
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
CELL = 254
SOILS = 'tarmac', 'green', 'dry', 'dirt', 'stone', 'sand', 'concrete', 'crag', 'strata', 'scree'       # the last three: rough rock, rock in layers, broken rock
K = len(SOILS)
INSTEAD = dict(green=('dry', 'dirt'), dry=('green', 'dirt'), dirt=('stone', 'sand', 'dry'), stone=('dirt', 'tarmac', 'sand'), sand=('dirt', 'dry', 'stone'), tarmac=('stone', 'dirt', 'dry'), concrete=('tarmac', 'stone', 'sand'), crag=('strata', 'scree', 'stone'), strata=('crag', 'scree', 'stone'), scree=('crag', 'stone', 'dirt'))     # nearest in kind; each list and its first's reach every four
NONE = re.compile(r'road(?!cut)|tarmac|asphalt|concrete|slab|pave|kerb|field|irrigation|harv|crop|plough|wall|floor|brick|tile|rail|freeway|marking|crack(?!ed)|metal|wood|court|pitch|golf|_lod$|slod|water|foam')
WORDS = (('sand', r'sand(?!y)|shell|lakebed|beach|bch'), ('grass', r'grass|lush|scrub|bush|bsh|veg|moss|forest|weed|hills|lawn|green|grn'),
         ('stone', r'rock|scree|shale|stone|grav|grvl|rubble|quarry|peak|spine|boulder|cliff'), ('dirt', r'dirt|soil|mud|earth|ridge|ground|grnd|breaker|track|deshill|desert|canyon|erod|bank|clay|dust'))
FARMED = re.compile(r'field|irrigation|harv|crop|plough')
ROCK = re.compile(r'canyon_?rock|rockface|eroded_?rock|spinerock|mugurock|gav_rock|cliff|roadcut|strata|(^|_)rock_?\d')          # faces of real rock
OVERLAYS = {'0x1510ebe7', '0x2195ab', '0x6473cd91', '0x1c1c2570', '0xf08729d4'}
LONG, FINE = 5.0, 1.8                           # metres: longest side of a triangle; near overlays
RARE = 30                                       # triangles at a cell's edge for whose soils a piece of its own is worth it: fewer give way
COST = .005                                     # share of a cell's ground that may change so that its edge goes with the neighbour's
MOST = 40000                                    # points of one piece
BENT = 2.2                                      # metres by which an earlier step had moved some of the finished ground
SEA, OVER = -2.0, .6                            # metres: no new ground deeper than this under water, nor where the land lies this much higher
RIM = 3.0                                       # metres the new ground reaches past the old, where it runs down onto the land


def soil_of(name, colour=None):
    """the kind of ground an old picture shows, or None"""
    if not name or NONE.search(name):
        return None
    for kind, rx in WORDS:
        if re.search(rx, name):
            if kind == 'grass':
                return 'green' if colour is not None and colour[1] > colour[0] * 1.02 else 'dry'
            return kind
    return None


WEAR = re.compile(r'^(im_road_0(09b|10b|12|17|19|29|30)|cs_rsn_sl_townroad_0[245]a?|cs_rsn_sl_road_000(1|7a))(_drk|dark)?$')     # even, worn tarmac: no line and no edge in the picture


def overlay_soil(name, colour=None):
    """the same for a picture that lies over the ground; worked earth counts as dirt there, worn tarmac fades into the earth beside it"""
    if name and WEAR.search(name):
        return 'tarmac'
    return soil_of(name, colour) or ('dirt' if name and FARMED.search(name) and not re.search(r'road|wall|pipe|metal', name) else None)


LAYERS = (('scree', r'blasted_?rock|rubble_?rock|shale_?rock'), ('strata', r'canyon_?rock|roadcut|strata'), ('crag', ROCK), ('stone', r'gravel_?road|river_(rck|lite)|flatrck|coastalrock|corel'), ('dirt', r'dirt_?road|_farm_?(\d|drk)|roots|mud_?crack|wash_|ditch(bnk|wash)|foot_?path|mntorng|debris|chips'), ('dry', r'forest_?floor|leaf|scrabl_gras|reeds'), ('sand', r'_uwg_|_pk_port'),
          ('concrete', r'concrete|_conc_|bhcon|alleycrack|storm_?drain|storm_dirty|ditchfloor|_drain_|chan_base|sl_freeway1_000[16]b?$'), ('tarmac', r'(?<!rail)road|tarmac|asphalt'),
          ('dirt', r'litter|drtrak|undertree'), ('dry', r'descreak|crack_gnd'), ('green', r'mountainbrush'), ('sand', r'ap_salt'))


def paved(name):
    return layer_soil(name) in ('tarmac', 'concrete')


def layer_soil(name, colour=None):
    """the same for one layer of a blend: there roads, concrete, gravel and tilled earth fade into what lies beside them"""
    for kind, rx in LAYERS if name and not re.search(r'_lod$|slod|wall|floor_?tile', name) else ():
        if re.search(rx, name):
            return kind
    return overlay_soil(name, colour)


def palette(share):
    """the four soils of a piece, and which of them stands in for the others: {soil: channel}"""
    first = sorted(SOILS, key=lambda s: -share.get(s, 0.0))[:4]
    use = tuple(s for s in SOILS if s in first)
    to = {s: i for i, s in enumerate(use)}
    for s in SOILS:
        if s not in use:
            to[s] = use.index(next(o for o in INSTEAD[s] + INSTEAD[INSTEAD[s][0]] + use if o in use))
    return use, to


def shares(second, first=None, mask=None):
    """the old blend: green and blue of a point's second colour pick among four layers; first alpha lets a mask in"""
    c = second[:, :3].astype(float) / 255
    if mask is not None:
        a = first[:, 3:4].astype(float) / 255
        c = mask * (1 - a) + c * a
    g, b = c[:, 1], c[:, 2]
    return np.stack([(1 - g) * (1 - b), (1 - g) * b, g * (1 - b), g * b], 1)


def cut_long(point, tris, limit):
    """halves every side longer than its limit. point: n x k (first three the place); a side is judged by itself, so no cracks open"""
    for _ in range(8):
        e = np.stack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]], 1).reshape(-1, 2)
        s = np.sort(e, 1)
        u, inv = np.unique(s[:, 0].astype(np.int64) << 32 | s[:, 1], return_inverse=True)
        a, b = (u >> 32).astype(int), (u & 0xFFFFFFFF).astype(int)
        long = np.linalg.norm(point[a, :3] - point[b, :3], axis=1) > np.minimum(limit[a], limit[b]) * 1.001
        if not long.any():
            break
        new = np.full(len(u), -1)
        new[long] = len(point) + np.arange(long.sum())
        point = np.concatenate([point, (point[a[long]] + point[b[long]]) / 2])
        limit = np.concatenate([limit, np.minimum(limit[a[long]], limit[b[long]])])
        m = new[inv.reshape(-1)].reshape(-1, 3)
        n = (m >= 0).sum(1)
        out = [tris[n == 0]]
        k = np.flatnonzero(n == 1)
        if len(k):
            j = (m[k] >= 0).argmax(1)
            p, q, r, x = tris[k, j], tris[k, (j + 1) % 3], tris[k, (j + 2) % 3], m[k, j]
            out += [np.stack([p, x, r], 1), np.stack([x, q, r], 1)]
        k = np.flatnonzero(n == 2)
        if len(k):
            j = (m[k] < 0).argmax(1)            # the side that stays whole: p-q
            p, q, r = tris[k, j], tris[k, (j + 1) % 3], tris[k, (j + 2) % 3]
            x, y = m[k, (j + 1) % 3], m[k, (j + 2) % 3]
            out += [np.stack([x, r, y], 1), np.stack([p, q, x], 1), np.stack([p, x, y], 1)]
        k = np.flatnonzero(n == 3)
        if len(k):
            (p, q, r), (x, y, z) = tris[k].T, m[k].T
            out += [np.stack(v, 1) for v in ((p, x, z), (x, q, y), (z, y, r), (x, y, z))]
        tris = np.concatenate(out)
    return point, tris


def weld(point, tris, grid=.02):
    """points at the same place become one, with the mean of what they carry: models meet without a seam"""
    _, first, inv, n = np.unique(np.rint(point[:, :3] / grid).astype(np.int64), axis=0, return_index=True, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    out = np.stack([np.bincount(inv, point[:, k], len(n)) / n for k in range(point.shape[1])], 1)
    out[:, :3] = point[first, :3]
    t = inv[tris]
    t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]
    _, one = np.unique(np.sort(t, 1), axis=0, return_index=True)
    return out, t[np.sort(one)]


def key(q):
    q = q.astype(np.int64) + (1 << 20)
    return q[:, 0] << 42 | q[:, 1] << 21 | q[:, 2]


class Finder:
    """which of these triangles a point lies on"""

    def __init__(self, tris, size=.5):
        from ls_clear_ground import points
        self.t, self.size = tris, size
        ids, at = [], []
        big = np.linalg.norm(tris - tris.mean(1)[:, None], axis=2).max(1)
        order = np.argsort(big)
        for part in np.array_split(order, max(1, len(order) // 4000)):
            for k in part if big[part].max(initial=0) > 6 * size else []:
                p = points(tris[k:k + 1], size * .8)
                at.append(p), ids.append(np.full(len(p), k))
            if big[part].max(initial=0) <= 6 * size:
                g = np.array([(a, b, 12 - a - b) for a in range(13) for b in range(13 - a)]) / 12
                p = np.einsum('sk,tkc->tsc', g, tris[part])
                at.append(p.reshape(-1, 3)), ids.append(np.repeat(part, len(g)))
        if at:
            k, i = key(np.floor(np.concatenate(at) / size)), np.concatenate(ids)
            u = np.unique(np.stack([k, i], 1), axis=0)
            self.k, self.i = u[:, 0], u[:, 1]
        else:
            self.k = self.i = np.zeros(0, np.int64)

    def on(self, p, off=.03):
        """for every point the number of its triangle, or -1; and how far off it lies"""
        best, far = np.full(len(p), -1), np.full(len(p), np.inf)
        base = np.floor(p / self.size)
        for d in np.ndindex(3, 3, 3):
            q = key(base + np.array(d) - 1)
            a, b = np.searchsorted(self.k, q), np.searchsorted(self.k, q, 'right')
            n = b - a
            if not n.any():
                continue
            who = np.repeat(np.arange(len(p)), n)
            tri = self.i[np.repeat(a - np.r_[0, np.cumsum(n)[:-1]], n) + np.arange(n.sum())]
            t, x = self.t[tri], p[who]
            u, v, w = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0], x - t[:, 0]
            nn = np.cross(u, v)
            l2 = np.maximum((nn * nn).sum(1), 1e-12)
            c, e = (np.cross(w, v) * nn).sum(1) / l2, (np.cross(u, w) * nn).sum(1) / l2
            h = np.abs((w * nn).sum(1)) / np.sqrt(l2)
            ok = np.flatnonzero((h < off) & (c > -.02) & (e > -.02) & (c + e < 1.02))
            ok = ok[np.argsort(-h[ok])]         # the nearest is written last
            ok = ok[h[ok] < far[who[ok]]]
            best[who[ok]], far[who[ok]] = tri[ok], h[ok]
        return best, far


def mixed_in(point, over):
    """overlays, in their order: at each ground point their soil takes the share that their see-through value gives it. over: [(samples n x 4: place, share; soil number; colour)]"""
    for p, soil, colour in over:
        size = .8
        k = key(np.floor(np.c_[p[:, :2] / size, p[:, 2] / 1.6]))
        o = np.argsort(k)
        k, p = k[o], p[o]
        near, far = np.zeros(len(point)), np.full(len(point), size)
        box = (point[:, :3] > p[:, :3].min(0) - size).all(1) & (point[:, :3] < p[:, :3].max(0) + size).all(1)
        who = np.flatnonzero(box)
        base = np.floor(np.c_[point[who, :2] / size, point[who, 2] / 1.6])
        for d in np.ndindex(3, 3, 3):
            q = key(base + np.array(d) - 1)
            a, n = np.searchsorted(k, q), 0
            n = np.searchsorted(k, q, 'right') - a
            if not n.any():
                continue
            w = np.repeat(who, n)
            j = np.repeat(a - np.r_[0, np.cumsum(n)[:-1]], n) + np.arange(n.sum())
            h = np.linalg.norm(point[w, :2] - p[j, :2], axis=1)
            s = np.argsort(-h)
            w, j, h = w[s], j[s], h[s]
            ok = h < far[w]
            near[w[ok]], far[w[ok]] = p[j[ok], 3], h[ok]
        a = near[:, None]
        one = np.zeros(len(SOILS))
        one[soil] = 1
        point[:, 6:6 + K] = point[:, 6:6 + K] * (1 - a) + one * a
        point[:, -3:] = point[:, -3:] * (1 - a) + np.asarray(colour) * a
    return point


def heights(p):
    """the land's height at these places"""
    q, x0, y0 = LAND
    x, y = np.clip(p[:, 0] - x0, 0, q.shape[1] - 1.001), np.clip(p[:, 1] - y0, 0, q.shape[0] - 1.001)
    i, k = x.astype(int), y.astype(int)
    u, v = x - i, y - k
    return (q[k, i] * (1 - u) + q[k, i + 1] * u) * (1 - v) + (q[k + 1, i] * (1 - u) + q[k + 1, i + 1] * u) * v


def within(p, ground, reach_, up=BENT + .3):
    """which places have one of the ground's samples this near"""
    k = np.unique(key(np.floor(np.c_[ground[:, :2] / reach_, ground[:, 2] / up])))
    base, out = np.floor(np.c_[p[:, :2] / reach_, p[:, 2] / up]), np.zeros(len(p), bool)
    for d in np.ndindex(3, 3, 3):
        q = key(base + np.array(d) - 1)
        j = np.minimum(np.searchsorted(k, q), len(k) - 1)
        out |= k[j] == q
    return out


def rim(point, tris, keep, land, gentle=.8, step=1.2):
    """only the triangles to keep, the points at their edge laid onto the land and the next ones half way: no step where the land takes over"""
    use = np.zeros(len(point), bool)
    use[tris[keep]] = True
    edge = np.zeros(len(point), bool)
    edge[tris[~keep]] = True
    edge &= use
    t = tris[keep]
    near = np.zeros(len(point), bool)
    near[t[edge[t].any(1)]] = True
    d = land - .12 - point[:, 2]
    d[(np.abs(d) > step) | (point[:, 5] < gentle * np.maximum(np.linalg.norm(point[:, 3:6], axis=1), 1e-9))] = 0        # not at a cliff's foot
    point[:, 2] += np.where(edge, d, np.where(near, d / 2, 0))
    return point, t


def turn(p):
    x, y, z, w = p[3:7]
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def start(a, write):
    global LAND, A, WRITE, SH, COL, MASK, FILES, ZDR, D, MK, CO, YDR, LIN, DW, PLACED
    A, WRITE = a, write
    LAND = np.load(a['land'], mmap_mode='r'), *a['land_at']
    sys.path[:0] = [a['ydr'], a['atlas']]
    import ydr as YDR
    import ls_drawn as D
    import ls_rage9 as L
    import pieces
    DW, ZDR = L.tools(a['vise'])
    SH, COL, MASK = json.load(open(a['shaders'])), json.load(open(a['colours'])), {}
    FILES = pickle.load(open(a['matches'], 'rb'))['files']
    MK = {k: pieces.Maker(f'{a["moulds"]}/{k}', 0.0) for k in os.listdir(a['moulds'])}
    sys.path[:0] = [a['vise'] + '/stream-prop']
    PLACED = placed(a['lists'], a['pieces']) if a.get('lists') else []


def lin(c):
    return (np.asarray(c, float)[:3] / 255) ** 2.2


def mask_of(name):
    if name not in MASK:
        from PIL import Image
        f = glob.glob(f'{A["masks"]}/*/{name}.png')
        MASK[name] = np.asarray(Image.open(f[0]).convert('RGB').resize((64, 64), Image.BOX), float) / 255 if f else None
    return MASK[name]


def ground_of(models, box):
    """what lies in a box of the map: (points n x 15: place, facing, shares of the soils, colour; triangles; overlays; triangles that go n x 3 x 3; those that stay)"""
    P, T, over, go, stay, base = [], [], [], [], [], 0
    for s, places in models:
        f = f'{A["raw"]}/{s}.ydr'
        if s not in SH or not os.path.exists(f):
            continue
        try:
            geo = YDR.load(f)
        except Exception as e:                  # one unreadable model must not stop the district; it is reported
            print('unreadable', s, repr(e)[:80], flush=True)
            continue
        for place in places:
            R, at = turn(place), np.array(place[:3]) + [-10850, 9090, 0]
            for sh, V, ix in geo:
                name, r = SH[s][sh]
                ix = ix[(ix[:, 0] != ix[:, 1]) & (ix[:, 1] != ix[:, 2]) & (ix[:, 0] != ix[:, 2])]
                if not len(ix):
                    continue
                xyz = V[0][:, :3].astype(float) * ([place[7], place[7], place[8]] if len(place) > 8 else 1) @ R.T + at
                nrm = (V[3][:, :3].astype(float) if 3 in V else np.tile([0, 0, 1.], (len(xyz), 1))) @ R.T
                mid = xyz[ix].mean(1)
                here = ((mid[:, 0] > box[0]) & (mid[:, 1] > box[1]) & (mid[:, 0] < box[2]) & (mid[:, 1] < box[3]))
                ix = ix[here]
                if not len(ix):
                    continue
                t = xyz[ix]
                n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
                up = np.abs(n[:, 2]) / np.maximum(np.linalg.norm(n, axis=1), 1e-9)
                layers = [r.get(f'texturesampler_layer{i}') for i in range(4)]
                if any(layers) and 5 in V:
                    m = None
                    if 'lookupsampler' in r and 7 in V and 4 in V and mask_of(r['lookupsampler']) is not None:
                        k = mask_of(r['lookupsampler'])
                        uv = np.nan_to_num(V[7][:, :2].astype(float)) % 1.0
                        i = np.minimum((uv * 64).astype(int), 63)
                        m = k[i[:, 1], i[:, 0]]
                    w = shares(V[5], V.get(4), m)
                    first = next(x for x in layers if x)
                    kinds = [layer_soil(x or first, COL.get(x or first)) for x in layers]
                    five, colour, other = np.zeros((len(xyz), K)), np.zeros((len(xyz), 3)), np.zeros(len(xyz))
                    for i, kind in enumerate(kinds):
                        if kind is None:
                            other += w[:, i]
                            continue
                        five[:, SOILS.index(kind)] += w[:, i]
                        colour += w[:, i:i + 1] * lin(COL.get(layers[i] or first, (120, 110, 90)))
                    left = np.maximum(1 - other, 1e-6)[:, None]
                    none = other > .97
                    five, colour = five / left, colour / left
                    good = (other[ix].mean(1) < .5) & ~none[ix].all(1)
                    if none.any() and good.any():       # points of pure road beside soil: worn dirt
                        five[none], colour[none] = np.eye(K)[SOILS.index('dirt')], lin((150, 135, 110))
                    stay.append(t[~good])
                    go.append(t[good])
                    if good.any():
                        nrm = np.nan_to_num(nrm)
                        P.append(np.c_[xyz, nrm, five, colour]), T.append(ix[good] + base)
                        base += len(xyz)
                elif name in OVERLAYS and 4 in V and V[4][:, 3].min() < 20 and overlay_soil(r.get('diffusesampler')):
                    pic = r['diffusesampler']
                    kind = overlay_soil(pic, COL.get(pic))
                    g = np.array([(a, b, 6 - a - b) for a in range(7) for b in range(7 - a)]) / 6
                    size = np.linalg.norm(t - t.mean(1)[:, None], axis=2).max(1)
                    c = np.c_[xyz, V[4][:, 3] / 255.0][ix]
                    for big in (False, True):
                        k = (size > 3) == big
                        if k.any():
                            g_ = np.array([(a, b, 30 - a - b) for a in range(31) for b in range(31 - a)]) / 30 if big else g
                            over.append((np.einsum('sk,tkc->tsc', g_, c[k]).reshape(-1, 4), SOILS.index(kind), lin(COL.get(pic, (120, 110, 90)))))
                    go.append(t)
                elif up.max() > .3:
                    stay.append(t[up > .3])
    cat = lambda v: np.concatenate(v) if v else np.zeros((0, 3, 3))
    return (np.concatenate(P) if P else np.zeros((0, 9 + K))), (np.concatenate(T) if T else np.zeros((0, 3), int)), over, cat(go), cat(stay)


def laid(point, tris):
    """(points, triangles, places in the pictures): flat ground is seen from above, steep ground from the side it faces most; where that changes a point is there twice"""
    n = np.cross(point[tris[:, 1], :3] - point[tris[:, 0], :3], point[tris[:, 2], :3] - point[tris[:, 0], :3])
    size = np.maximum(np.linalg.norm(n, axis=1), 1e-9)
    c = np.stack([np.bincount(tris.ravel(), np.repeat(n[:, k], 3), len(point)) for k in range(3)], 1)[tris].sum(1)       # evened out, or it would flicker from one to the next
    c = np.abs(c) / np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-9)
    own = np.abs(n) / size[:, None]
    side = np.where((c[:, 2] > .6) | (size < 1e-8), 0, np.where(c[:, 0] > c[:, 1], 1, 2))
    drawn_out = own[np.arange(len(n)), np.array([2, 0, 1])[side]] < .45                  # there it goes by itself
    side = np.where(drawn_out, np.array([1, 2, 0])[own.argmax(1)], side)
    u, inv = np.unique(tris.astype(np.int64) * 3 + side[:, None], return_inverse=True)
    p, s = point[u // 3], u % 3
    uv = np.where((s == 0)[:, None], np.c_[p[:, 0], -p[:, 1]], np.where((s == 1)[:, None], np.c_[p[:, 1], -p[:, 2]], np.c_[p[:, 0], -p[:, 2]]))
    return p, inv.reshape(-1, 3), uv


def pack(v):
    """a direction as the game stores it"""
    v = v / np.maximum(np.abs(v).sum(1, keepdims=True), 1e-9)
    x, y = v[:, 0], v[:, 1]
    down = v[:, 2] < 0
    x, y = np.where(down, (1 - np.abs(y)) * np.where(x >= 0, 1, -1), x), np.where(down, (1 - np.abs(x)) * np.where(y >= 0, 1, -1), y)
    a, b = (np.clip(np.rint((c * .5 + .5) * 1023), 0, 1023).astype(np.uint32) for c in (x, y))
    return a | b << 10 | np.uint32(0x80000000)


def by_bytes(share):
    """shares as four bytes that sum to 255"""
    q = share / np.maximum(share.sum(1, keepdims=True), 1e-9) * 255
    f = np.floor(q).astype(int)
    left = 255 - f.sum(1)
    order = np.argsort(-(q - f), 1)
    for i in range(3):
        f[np.arange(len(f)), order[:, i]] += left > i
    return f.astype(np.uint8)


LIGHT = .25                             # how much of that stays: the far ground has none of it, and a hill must not change its brightness on the way there


def lighter(t):
    """colours of points from 0 to 1, nearer to 1"""
    return np.asarray(t, float) ** LIGHT


def tint(colour, share, means):
    """what brings the native soils nearer to the old colour there: half of its light and dark, a quarter of its hue; never brighter than the picture"""
    t = np.maximum(colour, .01) / np.maximum(share @ means, .01)
    light = t @ [.21, .72, .07]
    t = light[:, None] ** .5 * (t / light[:, None]) ** .25
    t = lighter(np.clip(t / np.maximum(t.max(1, keepdims=True), 1.0), .3, 1))
    return np.rint(t * 255).astype(np.uint32)


def build(name, point, tris, at):
    """one piece as bytes, and its box"""
    from ls_rage9 import by_place
    point, tris, uv = laid(point, tris)
    tris = tris[by_place(point[:, :3], tris)]
    n = len(point)
    share = point[:, 6:6 + K].sum(0)
    use, to = palette(dict(zip(SOILS, share)))
    four = np.zeros((len(point), 4))
    for i, s in enumerate(SOILS):
        four[:, to[s]] += point[:, 6 + i]
    four /= np.maximum(four.sum(1, keepdims=True), 1e-9)
    mk = MK['-'.join(use)]
    c = tint(point[:, -3:], four, np.array([lin(A['means'][s]) for s in use]))
    w = by_bytes(four).astype(np.uint32)
    arrays = [np.ascontiguousarray(v) for v in ((point[:, :3] - at).astype('<f4'), pack(point[:, 3:6]), c[:, 0] | c[:, 1] << 8 | c[:, 2] << 16 | np.uint32(0xFF000000), w[:, 0] | w[:, 1] << 8 | w[:, 2] << 16 | np.uint32(0xFF000000),         # what the first three leave is the fourth
                                                uv.astype('<f4'))]
    ptr = [v.ctypes.data_as(ctypes.c_void_p) for v in arrays]
    t = np.ascontiguousarray(tris, '<i4')
    o, off, q = (ctypes.c_int * 6)(), (ctypes.c_int * 9)(), (ctypes.c_float * 6)()
    k = mk.d.loose_mesh(n, *ptr, len(t), t.ctypes.data_as(ctypes.c_void_p), mk.head, mk.ids, mk.points, len(mk.points), mk.index, len(mk.index), o, off, q)
    if k != n:
        raise ValueError(f'{name}: {k}')
    S, G = mk.finish(o, off, q)
    S = bytearray(S)
    S[mk.at['name']:mk.at['name'] + 32] = (name + '.#dr').encode().ljust(32, b'\0')
    return mk.file([(name, (S, G))], True), q[:3], q[3:]


def corners_of(f):
    """(file, its parts with their corners in the map); from the piece as it was before this tool"""
    from ls_standins import parts_of
    path, kept = f'{A["pieces"]}/{f}', f'{A["keep_in"]}/{f}'
    raw = open(kept if os.path.exists(kept) else path, 'rb').read()
    return raw, *parts_of(ZDR, D, raw, f, FILES[f])


def misfit(f):
    """what is wrong with a piece, if its record does not fit it"""
    try:
        corners_of(f)
    except Exception as e:
        return f'{f}: {type(e).__name__} {e}'


def is_soil(was):
    """whether an old part mostly showed soil: {(key, name): area}"""
    return sum(v for k, v in was.items() if layer_soil(k[1])) >= .3 * sum(was.values()) if was else False


def part_of(t, finder, goes, off=.012):
    """which triangles lie exactly in a surface that goes: the first conversion had cut many of them into small ones"""
    out, mid = np.ones(len(t), bool), t.mean(1)
    for p in (mid, *(mid + (t[:, k] - mid) * .9 for k in range(3))):
        k, _ = finder.on(p, off)
        out &= (k >= 0) & goes[np.maximum(k, 0)]
    return out


def take_out(cell):
    """takes the ground that is made anew out of the finished pieces of a cell and gives back its corners; a part that nothing is known of was moved by an earlier step"""
    from ls_one_ground import without
    out, gone_, got = [], [], [(f, *corners_of(f)) for f in cell['files']]
    flat = [t.reshape(-1, 3) for _, _, _, parts in got for was, _, t in parts if is_soil(was) or not was]
    if not flat:
        return out, gone_
    lo, hi = np.min([v.min(0) for v in flat], 0)[:2] - 5, np.max([v.max(0) for v in flat], 0)[:2] + 5
    _, _, _, go, stay = ground_of(reaching(cell['all'], (*lo, *hi)), (*lo, *hi))
    if not len(go):
        return out, gone_
    all_ = np.concatenate([go, stay])
    finder, goes = Finder(all_), np.arange(len(all_)) < len(go)
    for f, raw, r, parts in got:
        gfx, n, area, soil = bytearray(r.gfx), 0, 0.0, 0.0
        for was, span, t in parts:
            if was and not is_soil(was):
                continue
            side = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
            size = np.linalg.norm(side, axis=1) / 2
            i, far = finder.on(t.mean(1), .06)
            gone = (i >= 0) & goes[np.maximum(i, 0)] & (size > 0)
            hard = bool(was) and paved(max(was, key=was.get)[1])
            if hard and gone.any():                 # a road or pavement goes only where it is the very same surface: others may lie close over it
                gone[gone] = part_of(t[gone], finder, goes)
            if was and not hard and (i < 0).any():               # soil that an earlier step had moved a little: left there it lies over the new ground as a slab
                miss = np.flatnonzero((i < 0) & (size > 0))
                for dz in (0, -.6, .6, -1.2, 1.2):
                    k, _ = finder.on(t[miss].mean(1) + [0, 0, dz], .32)
                    gone[miss] |= (k >= 0) & goes[np.maximum(k, 0)]
            if not was:
                for dz in (-2, -1.4, -.7, 0, .7, 1.4, 2):
                    k, h = finder.on(t.mean(1) + [0, 0, dz], .75)
                    i = np.where((i < 0) & (k >= 0) | (k >= 0) & (np.abs(dz) + h < far), k, i)
                    far = np.where(k >= 0, np.minimum(far, np.abs(dz) + h), far)
                gone = (i >= 0) & goes[np.maximum(i, 0)] & (size > 0)
            soil += float(size.sum())
            if gone.any():
                gfx[span] = without(bytes(r.gfx[span]), gone)
                n += int(gone.sum())
                area += float(size[gone].sum())
                gone_.append(t[gone])
        if n and WRITE:
            path, kept = f'{A["pieces"]}/{f}', f'{A["keep_in"]}/{f}'
            if not os.path.exists(kept):
                os.makedirs(A['keep_in'], exist_ok=True)
                shutil.copy2(path, kept)
            with open(path + '.tmp', 'wb') as o:
                o.write(raw[:16] + bytes(r.sys) + bytes(gfx))
            os.replace(path + '.tmp', path)
        out.append((f, n, area, soil))
    return out, gone_


def reaching(models, box):
    return [(s, [p]) for s, p, b in models if b[0] < box[2] and b[2] > box[0] and b[1] < box[3] and b[3] > box[1]]


def first(cell):
    """round one: the old ground goes; where it was is kept for round two, sorted by cell"""
    from ls_clear_ground import points
    old, gone = take_out(cell)
    if gone:
        p = points(np.concatenate(gone), .9)
        c = np.floor(p[:, :2] / CELL).astype(int)
        for i, k in np.unique(c, axis=0):
            np.save(f'{A["tmp"]}/{i}_{k}_{cell["name"]}.npy', p[(c == (i, k)).all(1)].astype('f4'))
    return old


def over_places(tris, places, size=2.0, off=.6):
    """only the triangles that can lie at one of the places: the rest would take more memory than there is"""
    if not len(tris) or not len(places):
        return tris[:0]
    at = places[:, :2].min(0) - size
    n = np.ceil((places[:, :2].max(0) - at) / size).astype(int) + 2
    grid = np.zeros(n + 1, np.int64)
    i, k = (np.floor((places[:, a] - at[a]) / size).astype(int) + 1 for a in (0, 1))
    np.add.at(grid, (i, k), 1)
    grid = grid.cumsum(0).cumsum(1)                 # how many places lie in a box: four look-ups
    lo = np.clip(np.floor((tris[:, :, :2].min(1) - off - at) / size).astype(int), 0, n)
    hi = np.clip(np.floor((tris[:, :, :2].max(1) + off - at) / size).astype(int) + 1, 0, n)
    count = grid[hi[:, 0], hi[:, 1]] - grid[lo[:, 0], hi[:, 1]] - grid[hi[:, 0], lo[:, 1]] + grid[lo[:, 0], lo[:, 1]]
    return tris[(count > 0) & (tris[:, :, 2].min(1) < places[:, 2].max() + off) & (tris[:, :, 2].max(1) > places[:, 2].min() - off)]


def drawn_near(cell):
    """what the finished pieces still show in and round a cell, city and bridge as well: corners in the map"""
    x, y = ((v + .5) * CELL for v in cell['at'])
    i, k = cell['at']
    out = []
    for name, folder, key_, at in PLACED:
        if name.startswith('lse_'):
            m = re.match(r'lse_(m?\d+)_(m?\d+)', name)
            a, b = (int(v.replace('m', '-')) for v in m.groups())
            if abs(a - i) > 1 or abs(-b - k) > 1:
                continue
        elif np.hypot(at[0] - x, at[1] - y) > 480:
            continue
        for t, _, _, solid in drawn_in(f'{folder}/{key_}').get(name, []):
            t = t + at
            c = t.mean(1)
            out.append(t[(np.abs(c[:, 0] - x) < CELL / 2 + 25) & (np.abs(c[:, 1] - y) < CELL / 2 + 25)])
    return np.concatenate(out) if out else np.zeros((0, 3, 3))


@functools.lru_cache(60)
def drawn_in(path):
    import rhash
    names = {rhash.joaat(n): n for n, *_ in PLACED}
    return {names.get(k, k): v for k, v in D.models(path, DW, ZDR).items()}


def placed(lists, pieces):
    """[(name, folder, file, place)] of the near pieces in the countryside, the city and at the bridge"""
    out, root = [], os.path.dirname(pieces)
    for name, folder, kinds in (('11_ls_rest', 'lsrest', 'lse_'), ('10_ls_city', 'lscity', 'lsc_'), ('05_ls_bridge', 'lsbridge', 'lsb_')):
        have = set(os.listdir(f'{root}/{folder}'))
        with open(f'{lists}/{name}.json') as f:
            for p in json.load(f)['props']:
                f_ = next((p['name'] + e for e in ('.zdr', '.zdd') if p['name'] + e in have), None)
                if p['name'].startswith(kinds) and f_:
                    out.append((p['name'], f'{root}/{folder}', f_, np.array([p['x'], p['y'], p['z']])))
    return out


def one(cell):
    """round two: the new ground of a cell"""
    out = dict(cell=cell['name'], rows=[], made=0.0, tris=0)
    i, k = cell['at']
    was = [np.load(f) for a in (-1, 0, 1) for b in (-1, 0, 1) for f in glob.glob(f'{A["tmp"]}/{i + a}_{k + b}_*.npy')]
    x, y = (v * CELL for v in cell['at'])
    if not was and (not PLACED or any(n.startswith('lsc_') and np.hypot(at[0] - x - CELL / 2, at[1] - y - CELL / 2) < 300 for n, _, _, at in PLACED)):
        return out                                  # a place of the city, or nothing to do
    was = np.concatenate(was) if was else np.zeros((0, 3))
    wide = x - 15, y - 15, x + CELL + 15, y + CELL + 15           # with a rim, so that neighbours come out alike at their border
    point, tris, over, _, _ = ground_of(reaching(cell['all'], wide), wide)
    if not len(tris):
        return out
    point, tris = weld(point, tris)
    limit = np.full(len(point), LONG)
    for p, _, _ in over:                        # finer where an overlay has to show
        near = np.isin(key(np.floor(np.c_[point[:, :2] / 3, point[:, 2] / 3])), np.unique(np.concatenate([key(np.floor(p[:, :3] / 3) + np.array(d) - 1) for d in np.ndindex(3, 3, 3)])))
        limit[near] = FINE
    point, tris = cut_long(point, tris, limit)
    point = mixed_in(point, over)
    t = point[:, :3][tris]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    back = (n * point[:, 3:6][tris].sum(1)).sum(1) < 0            # triangles turn the way their points do
    tris[back] = tris[back][:, [0, 2, 1]]
    keep = within(t.mean(1), was, RIM / 2) if len(was) else np.zeros(len(tris), bool)
    land = heights(point)
    if PLACED:                                      # where the old ground was missing too: all the ground there is, unless something else is seen in its place
        c, flat = t.mean(1), land[tris].mean(1)
        free = np.flatnonzero(~keep & (c[:, 2] > SEA) & (flat - c[:, 2] < OVER))
        if len(free):
            keep[free] = Finder(over_places(drawn_near(cell), c[free]), 2.0).on(c[free], .35)[0] < 0
    if not keep.any():
        return out
    point, tris = rim(point, tris, keep, land)
    t = point[:, :3][tris]
    c, n = t.mean(1), np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    mine = (c[:, 0] >= x) & (c[:, 0] < x + CELL) & (c[:, 1] >= y) & (c[:, 1] < y + CELL)
    edge = np.zeros(len(point), bool)               # points that a neighbour has as well
    edge[tris[~mine]] = True
    inner = np.zeros(len(point), bool)
    inner[tris[mine]] = True
    edge &= inner
    tris = tris[mine]
    out['made'], out['tris'] = float(np.linalg.norm(n[mine], axis=1).sum() / 2), len(tris)
    point, todo = with_edge(point, tris, edge)
    k = 0
    while todo:
        q = todo.pop()
        used, inv = np.unique(q, return_inverse=True)
        if len(used) > MOST or len(q) > 60000:
            c = point[:, :3][q].mean(1)
            ax = int(np.ptp(c, axis=0)[:2].argmax())
            half = c[:, ax] < np.median(c[:, ax])
            todo += [q[half], q[~half]]
            continue
        part = point[used]
        at = np.round((part[:, :3].min(0) + part[:, :3].max(0)) / 2)
        name = f'{cell["name"]}_{80 + k}'
        k += 1
        data, lo, hi = build(name, part, inv.reshape(-1, 3), at)
        if WRITE:
            with open(f'{A["out"]}/{name}.zdr', 'wb') as h:
                h.write(data)
        out['rows'].append((name, *at.tolist(), list(lo), list(hi), len(data)))
    return out


def bound(job):
    """[(model, place, its box in the map)]"""
    s, places = job
    f = f'{A["raw"]}/{s}.ydr'
    if not os.path.exists(f):
        return []
    v = np.concatenate([V[0][:, :3].astype(float) for _, V, _ in YDR.load(f)])
    lo, hi = v.min(0), v.max(0)
    c = np.array([[a, b, e] for a in (lo[0], hi[0]) for b in (lo[1], hi[1]) for e in (lo[2], hi[2])])
    out = []
    for p in places:
        w = c @ turn(p).T + np.array(p[:3]) + [-10850, 9090, 0]
        out.append((s, p, (*w.min(0)[:2].tolist(), *w.max(0)[:2].tolist())))
    return out


def cells(models, files, box):
    """[{name, at, all: models that reach it or its pieces, files}]"""
    names, by = set(), collections.defaultdict(list)
    for _, _, b in models:
        for i in range(int(b[0] // CELL), int(b[2] // CELL) + 1):
            for k in range(int(b[1] // CELL), int(b[3] // CELL) + 1):
                names.add((i, k))
    for f in files:
        m = re.match(r'lse_(m?\d+)_(m?\d+)', f)
        if m:
            i, k = (int(v.replace('m', '-')) for v in m.groups())
            by[i, -k].append(f)
    out = []
    for i, k in sorted(names | set(by)):
        x, y = (i + .5) * CELL, (k + .5) * CELL
        if not box or (box[0] <= x <= box[2] and box[1] <= y <= box[3]):
            far = x - 700, y - 700, x + 700, y + 700
            out.append(dict(name=f'lse_{i:02d}_{-k:02d}'.replace('-', 'm'), at=(i, k), files=sorted(by[i, k]), all=[m for m in models if m[2][0] < far[2] and m[2][2] > far[0] and m[2][1] < far[3] and m[2][3] > far[1]]))
    return out


def main(settings, *more):
    t0, a = time.time(), json.load(open(settings))
    write = 'write' in more
    v = [float(m) for m in more if m not in ('all', 'write')]
    boxes = [v[i:i + 4] for i in range(0, len(v), 4)] or [None]
    files = pickle.load(open(a['matches'], 'rb'))['files']
    os.makedirs(a['out'], exist_ok=True)
    n, rows, known = collections.Counter(), [], a['bounds']
    with ProcessPoolExecutor(a.get('jobs', 6), initializer=start, initargs=(a, write)) as ex:
        if not os.path.exists(known):
            blocks = [(s, p) for f in glob.glob(a['blocks'] + '/blocks_c*.json') for v in json.load(open(f)).values() for s, _, p in v]
            pickle.dump([m for ms in ex.map(bound, blocks, chunksize=32) for m in ms], open(known, 'wb'))
        jobs = list({c['at']: c for box in boxes for c in cells(pickle.load(open(known, 'rb')), files, box)}.values())
        wrong = [w for w in ex.map(misfit, sorted({f for c in jobs for f in c['files']}), chunksize=8) if w]
        if wrong:                                   # before anything is written: half a job leaves holes
            sys.exit('nothing done, these do not fit their record:\n' + '\n'.join(wrong))
        shutil.rmtree(a['tmp'], ignore_errors=True)
        os.makedirs(a['tmp'])
        for old in ex.map(first, jobs):
            for _, k, area, soil in old:
                n['taken out'] += k
                n['old area gone'] += area
                n['old soil'] += soil
        for r in ex.map(one, jobs):
            n['cells'] += 1
            n['made'] += r['made']
            n['tris'] += r['tris']
            n['bytes'] += sum(q[6] for q in r['rows'])
            n['pieces'] += len(r['rows'])
            rows += r['rows']
    print({k: round(v) for k, v in n.items()}, 'written' if write else 'nothing written', round(time.time() - t0), 's')
    if write:
        register(a, rows, {j['name'] for j in jobs})


HARD = [SOILS.index(s) for s in ('tarmac', 'concrete')]
PAVED = 15.0                                    # so many times a paved place counts when kinds are chosen: a yard must not turn to earth because hills lie round it


def two_kinds(share):
    """the two kinds there is most of, with their shares; of two alike the first: whoever works it out gets the same"""
    q = np.rint(share * 200) * K - np.arange(K)
    rank = np.argsort(np.argsort(-q, 1, kind='stable'), 1, kind='stable')
    out = np.where(rank < 2, share, 0)
    return out / np.maximum(out.sum(1, keepdims=True), 1e-9)


def by_kind(point, tris, edge=None, most=6, least=.01, rounds=8, rare=RARE):
    """(points, triangles in lists that need no more than four kinds each, as a piece has no more): always the four that serve most of what is left.

    Rare mixtures give up a kind for one like it. That happens at the points, before anything is parted: so the pieces show the same where they meet.
    edge: points that the neighbouring cell has too. It chooses other fours, so they get at most two kinds and keep them; what lies further in adapts"""
    if not len(tris):
        return point, []
    point = point.copy()
    share = point[:, 6:6 + K]                       # a view: what changes here changes the points
    share[share <= .02] = 0                         # a trace of everything would take the place of what really lies there
    share /= np.maximum(share.sum(1, keepdims=True), 1e-9)
    fixed = np.zeros(len(point), bool) if edge is None else edge
    share[fixed] = two_kinds(share[fixed])
    size = np.linalg.norm(np.cross(point[tris[:, 1], :3] - point[tris[:, 0], :3], point[tris[:, 2], :3] - point[tris[:, 0], :3]), axis=1) + 1e-9
    size *= 1 + (PAVED - 1) * (share[tris].mean(1)[:, HARD].sum(1) > .4)
    worth = np.ones(K)
    worth[HARD] = 4
    fours = np.array([sum(1 << k for k in c) for c in itertools.combinations(range(K), 4)])
    has = (fours[:, None] >> np.arange(K) & 1).astype(bool)

    def needs():
        sets, which = np.unique(((share > 0)[tris].any(1) << np.arange(K)).sum(1), return_inverse=True)
        return sets, which.reshape(-1), (sets[None] & ~fours[:, None]) == 0

    sets, which, serves = needs()
    left, chosen = np.bincount(which, size), []
    whole = left.sum()
    while len(chosen) < most and left.sum() > 0:
        gain = serves @ left
        if not gain.max() > 0 or chosen and gain.max() < least * whole:
            break
        chosen.append(int(gain.argmax()))
        left[serves[chosen[-1]]] = 0
    chosen = chosen or [int((has @ share[tris].sum((0, 1))).argmax())]
    if fixed.any():                                 # the edge needs a four of its own where none of these has its kinds
        at = ((share > 0) & fixed[:, None])[tris].any(1)
        need, n = np.unique((at << np.arange(K)).sum(1), return_counts=True)
        fits = (need[None] & ~fours[:, None]) == 0
        n = n * fits.any(0) * ~fits[chosen].any(0)
        while (fits @ n).max() >= rare:
            chosen.append(int((fits @ n * 1e6 + has @ share[tris].sum((0, 1)) / len(tris)).argmax()))
            n = n * ~fits[chosen[-1]]
    like = [palette({s: 1.0 for s, on in zip(SOILS, has[c]) if on}) for c in chosen]
    turns = np.zeros((len(chosen), K, K))           # what each kind becomes in each of the chosen fours
    for n, (use, to) in enumerate(like):
        for k, s in enumerate(SOILS):
            turns[n, k, SOILS.index(use[to[s]])] = 1
    often = has[chosen].sum(0)
    for turn_ in itertools.count():
        lost = np.flatnonzero(~serves[chosen].any(0)[which])
        if not len(lost):
            break
        held = (share[tris[lost]] * fixed[tris[lost]][:, :, None]).sum(1)
        bits = ((held > 0) << np.arange(K)).sum(1)
        fits = (bits[:, None] & ~fours[chosen][None]) == 0                  # fours that leave the edge as it is, if there is one
        best = (share[tris[lost]].sum(1) * worth @ has[chosen].T + 1e3 * fits).argmax(1)
        at, first = np.unique(tris[lost].reshape(-1), return_index=True)
        stays = fixed[at] & (turn_ < 5 * rounds)          # where two edges pull at one point, one gives way in the end
        if not stays.all():
            at, first = at[~stays], first[~stays]
        if turn_ < rounds:
            share[at] = np.einsum('ij,ijk->ik', share[at], turns[np.repeat(best, 3)[first]])
        else:                                       # neighbours that keep undoing each other's choice: one kind there, the one that goes with most
            total = share[tris[lost]].sum(1) * worth if turn_ < 5 * rounds else np.ones((len(lost), K))        # at last the same one everywhere: that comes to an end
            total = np.where((held > 0).any(1, keepdims=True) & (turn_ < 5 * rounds), held, total)                                     # beside an edge: what the edge shows
            share[at] = np.eye(K)[((often + .5 * total) * (total > 0)).argmax(1)][np.repeat(np.arange(len(lost)), 3)[first]]
        sets, which, serves = needs()
    of = serves[chosen].argmax(0)[which]
    return point, [tris[of == i] for i in range(len(chosen)) if (of == i).any()]


def with_edge(point, tris, edge):
    """by_kind with the edge kept like the neighbour's, unless that costs the cell its own ground: then with more pieces, or else without"""
    size = np.linalg.norm(np.cross(point[tris[:, 1], :3] - point[tris[:, 0], :3], point[tris[:, 2], :3] - point[tris[:, 0], :3]), axis=1)
    lost = lambda q: float((np.abs(q[:, 6:6 + K] - point[:, 6:6 + K]).sum(1)[tris].mean(1) * size).sum() / 2 / max(size.sum(), 1e-9))
    plain = by_kind(point, tris)
    if not edge.any():
        return plain
    for rare in (RARE, 1):
        out = by_kind(point, tris, edge, rare=rare)
        if lost(out[0]) <= lost(plain[0]) + COST:
            return out
    return plain


def shared(pieces, alone, most=16):
    """{piece: shared file} for the smallest [(name, size, x, y)]: the game has room for only so many model files, so just `alone` of them get their own; neighbours lie together"""
    todo, out, k = [sorted(pieces, key=lambda p: p[1])[:max(len(pieces) - alone, 0)]], {}, 0
    while todo:
        q = todo.pop()
        if len(q) > most:
            ax = 2 if np.ptp([p[2] for p in q]) > np.ptp([p[3] for p in q]) else 3
            q = sorted(q, key=lambda p: (p[ax], p[0]))
            parts = -(-len(q) // most)
            cut = len(q) * (parts // 2) // parts
            todo += [q[cut:], q[:cut]]
        elif q:
            out.update({p[0]: f'lssoft_{k:03d}' for p in q})
            k += 1
    return out


def together(files):
    """one drawable dictionary (.zdd) with the models of {name: .zdr as bytes}"""
    from formats import split
    mk = next(iter(MK.values()))                    # all moulds have the same shell
    return mk.file([(n, split(raw)) for n, raw in files.items()])


def register(a, rows, done):
    """the pack's list and its types; pieces of the cells just done that were not made again are dropped"""
    start(a, True)                                  # until here only the helpers had what packing needs
    sys.path[:0] = [a['vise'] + '/stream-prop']
    import convert_ls_rage9 as C
    import ls_land as LL
    import map_types
    import rhash
    boxes = a['out'] + '/boxes.json'                # beside the pieces: the loader's list takes no fields of ours
    old = {p['name']: p for p in json.load(open(boxes))} if os.path.exists(boxes) else {}
    new = {r[0] for r in rows}
    for k in [k for k in old if k.rsplit('_', 1)[0] in done and k not in new]:
        del old[k]
        if os.path.exists(f'{a["out"]}/{k}.zdr'):
            os.remove(f'{a["out"]}/{k}.zdr')
    for r in rows:
        old[r[0]] = dict(name=r[0], visual_hash64=f'0x{rhash.mm3_64(r[0]):016X}', collision_hash64='0x0000000000000000', x=r[1], y=r[2], z=r[3], stream=420.0, solid=0, rx=0.0, ry=0.0, rz=0.0, lo=r[4], hi=r[5])
    props = [old[k] for k in sorted(old)]
    with open(boxes, 'w') as f:                     # first of all: where the pieces belong stands nowhere else
        json.dump(props, f)
    where, stream = shared([(p['name'], os.path.getsize(f'{a["out"]}/{p["name"]}.zdr'), p['x'], p['y']) for p in props], a['alone'], max(16, -(-max(len(props) - a['alone'], 0) // (a['groups'] - 6)))), a['stream']
    if len(set(where.values())) > a['groups']:
        sys.exit(f'{len(set(where.values()))} shared files, but only {a["groups"]} may be made: nothing installed')
    data = C.archetypes(map_types, open(a['donor_typ'], 'rb').read(), 'prop_am_camera_action_01a', [(p['name'], p['lo'], p['hi'], LL.TRY[0]) for p in props], 1200.0, dicts=where)
    os.makedirs(stream, exist_ok=True)
    for f in os.listdir(stream):                    # all of it was made here
        if re.fullmatch(r'(lse_m?\d+_m?\d+_(?:[89]\d|\d{3})\.zdr|lssoft_\d+\.zdd|ls_soft\.ztyp|boxes\.json)', f):
            os.remove(f'{stream}/{f}')
    for p in props:
        if p['name'] not in where:
            shutil.copy2(f'{a["out"]}/{p["name"]}.zdr', stream)
    for g in sorted(set(where.values())):
        with open(f'{stream}/{g}.zdd', 'wb') as f:
            f.write(together({n: open(f'{a["out"]}/{n}.zdr', 'rb').read() for n in where if where[n] == g}))
    with open(f'{stream}/ls_soft.ztyp', 'wb') as f:
        f.write(data)
    import ls_pictures
    ls_pictures.main(a['vise'], os.path.dirname(stream), a['pictures'])
    with open(a['list'], 'w') as f:
        json.dump({'format': 'gta6-ocean-bridge-addon-v1', 'props': [{k: v for k, v in p.items() if k not in ('lo', 'hi')} for p in props]}, f, indent=1)


if __name__ == '__main__':
    main(*sys.argv[1:])

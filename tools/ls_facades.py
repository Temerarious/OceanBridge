"""Parts window from wall on the facades whose old picture showed both, and gives the walls a native material.

The first conversion gave a part one material. Where the old picture was a sheet with walls and windows, whole facades became window glass.
Here every glass triangle finds its place in the old picture again, and each flat surface is looked at as a whole:
all window: it stays glass. All wall: it gets the native material of its kind in the colour the old picture had right there.
Both: nothing is cut. The surface keeps the one that is cheaper, and the other is laid on it as flat rectangles that stand out a
little: a grid of windows is then a pane with a few long strips of wall, and a wall with few windows is a wall with panes.
What is window the old shine picture tells, where there is one that says something: panes are bright in it. The other sheets were looked
at by eye (ls_facades.json: boxes in hundredths of the picture, left top right bottom). Of what is left, sheets with "window" in their name
stay as they are, and the rest is wall. Painted signs get their old picture back where the game already has it for another part.

usage: ls_facades.py look <settings.json> <matches.pkl> <table of our own pictures (ls_own.py)> <work folder>      finds the old pictures, their shine and the models that wore them
       ls_facades.py <settings.json> <matches.pkl> <materials.json> <work folder> <out folder> [write] [first=<folder>] [only names that start with this, ...]
settings: those of ls_soft_ground.py (raw, shaders, blocks, pieces, vise; jobs). first: the files as they were when the matches were made.
The finished pieces are only read. Changed files go to the out folder; beside it <out folder>-matches.pkl,
which fits them (no first= needed any more), and <out folder>-signs.json, the square metres of sign of each old picture."""
import collections
import functools
import glob
import hashlib
import io
import json
import os
import pickle
import re
import struct
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ls_wall_kinds as W  # noqa: E402
from ls_pictures import pictures  # noqa: E402

GLASS, PANE, WALL, SIGN = 0xb0533cc40b86fada, 0, 1, 99
SIDE = 512                                      # points of a picture, longest side
NEAR, FAR = (.02, .18, .8), (.06, .5, 5.0)      # metres the upper layer stands out; narrowest strip; square metres below which a surface is one thing
CLEAN = .03                                     # a surface with less than this of the other is one thing
MOST = 40000                                    # points of one part
DEAR = 12.0                                     # triangles per square metre that a surface may cost
FULL = 62000                                    # triangles of one part
SEEN = json.load(open(HERE + '/ls_facades.json')) if os.path.exists(HERE + '/ls_facades.json') else {}


# ---- the old pictures

def shine_says(rgb, shine):
    """which points of a sheet are panes by its shine picture; None: it says nothing (a copy of the picture, a relief, all the same)"""
    g = shine.max(2) / 255
    if (shine.max(2) - shine.min(2)).mean() > 25:
        return None
    if g.std() > .01 and np.corrcoef(g.ravel(), rgb.mean(2).ravel())[0, 1] > .93:
        return None
    high = np.percentile(g, 97)
    if high < .4:
        return np.zeros(g.shape, bool) if high < .3 else None
    if ((g > .3 * high) & (g < .75 * high)).mean() > .4:
        return None
    return g > max(.45, .6 * high)


def boxed(boxes, shape):
    out, (h, w) = np.zeros(shape, bool), shape
    for a, b, c, d in boxes:
        out[round(b * h / 100):round(d * h / 100), round(a * w / 100):round(c * w / 100)] = True
    return out


def even(a, kx, ky):
    """mean over a window of kx by ky points; the picture repeats"""
    for ax, k in ((1, kx), (0, ky)):
        if k < 2:
            continue
        n, k = a.shape[ax], min(k, a.shape[ax])
        c = np.cumsum(np.concatenate([np.zeros_like(np.take(a, [0], ax)), np.take(a, range(-(k // 2), n + k - k // 2), ax, mode='wrap')], ax), ax, dtype=float)
        a = (np.take(c, range(k, n + k), ax) - np.take(c, range(n), ax)) / k
    return a


def closed(on, kx, ky):
    """a mask without the gaps narrower than kx by ky points"""
    return even((even(on.astype(float), kx | 1, ky | 1) > 1e-6).astype(float), kx | 1, ky | 1) > 1 - 1e-6


class Sheet:
    """one old picture: its colours, which points are pane or sign, and how the surface looked"""

    def __init__(self, e, seen=None):
        from PIL import Image
        im = Image.open(e['file']).convert('RGB')
        f = SIDE / max(im.size)
        if f < 1:
            im = im.resize((max(16, round(im.width * f)), max(16, round(im.height * f))), Image.BOX)
        rgb = np.asarray(im, float)
        self.name, self.colour, shape = e['name'], W.linear(rgb).astype('f4'), rgb.shape[:2]
        say = seen or {}
        self.sign, self.how, pane = boxed(say.get('sign', ()), shape), 'eye', None
        if 'glass' in say:
            pane = boxed(say['glass'], shape)
        elif e.get('shine'):
            pane, self.how = shine_says(rgb, np.asarray(Image.open(e['shine']).convert('RGB').resize(im.size, Image.BOX), float)), 'shine'
        if pane is None:
            self.how = 'open' if re.search('win(?!g)|glass|glaz', self.name) else 'guess'
            pane = np.zeros(shape, bool)
        if say.get('old'):
            self.how, self.sign = 'old', np.ones(shape, bool)
        self.pane = pane & ~self.sign
        y = np.log(self.colour.mean(2) + .004)
        side, down = np.abs(y - np.roll(y, 1, 1)), np.abs(y - np.roll(y, 1, 0))
        k = max(shape) // 24
        a, b = even(side, k, k), even(down, k, k)
        self.lines = (np.maximum(a, b) > 2.6 * np.minimum(a, b)) & (np.maximum(a, b) > .1)
        self.rough = a + b
        self.plan = functools.lru_cache(64)(self._plan)

    def at(self, uv):
        """the points of the picture at these coordinates"""
        h, w = self.pane.shape
        return np.floor(uv[..., 1] % 1 * h).astype(int).clip(0, h - 1), np.floor(uv[..., 0] % 1 * w).astype(int).clip(0, w - 1)

    def _plan(self, kx, ky):
        """(cuts across, cuts down, what each field is, colours of the walls): the picture as few rectangles, nothing narrower than kx, ky points"""
        pane = closed(self.pane, 2 * kx, 2 * ky) & ~self.sign     # bars and blinds belong to their window
        full, pane = pane, even(pane.astype(float), kx | 1, ky | 1) > .5
        wall = np.sqrt(self.colour) * ~self.pane[..., None]
        sign = even(self.sign.astype(float), kx | 1, ky | 1) > .5
        h, w = pane.shape
        xs, ys = lines_of(np.concatenate([pane[..., None].astype(float), .6 * wall], 2), kx, ky)
        xs = beside(sides(pane, kx, ky) + sides(sign, kx, ky), xs, w, kx)
        ys = beside(sides(pane.T, ky, kx) + sides(sign.T, ky, kx), ys, h, ky)
        cell = lambda a: np.add.reduceat(np.add.reduceat(a.astype(float), ys[:-1], 0), xs[:-1], 1)
        size = np.outer(np.diff(ys), np.diff(xs))
        what = np.where(cell(full) > .5 * size, PANE, WALL)
        what[cell(self.sign) > .5 * size] = SIGN
        own = ~self.pane & ~self.sign
        n = np.maximum(cell(own), 1e-9)
        c = np.stack([cell(self.colour[..., i] * own) / n for i in range(3)], 2)
        which, colours = few(c[what == WALL], size[what == WALL])
        what[what == WALL] = which + WALL
        return np.array(xs) / w, np.array(ys) / h, what, colours


def sides(on, k, least):
    """where many points of a mask begin or end at the same place across: the sides of its panes, strongest first, at least k apart"""
    e = np.abs(np.diff(on.astype(float), axis=1)).sum(0)
    e = np.convolve(e, [.5, 1, .5], 'same')
    out = []
    for i in np.argsort(-e, kind='stable'):
        if e[i] < least:
            break
        if all(abs(i + 1 - c) >= k for c in out):
            out.append(int(i) + 1)
    return out


def beside(strong, cuts, whole_, k):
    """the strong cuts, and those of the others that are not too near to one; both ends stay"""
    out = []
    for c in list(strong) + list(cuts):
        if k <= c <= whole_ - k and all(abs(c - o) >= k for o in out):
            out.append(c)
    return [0] + sorted(out) + [whole_]


def lines_of(a, kx, ky, least=.045, most=160):
    """where to cut a picture (h x w x k) into fields that are even in themselves: halves it along the line with the greatest difference, again and again"""
    h, w = a.shape[:2]
    S = np.zeros((h + 1, w + 1, a.shape[2]))
    S[1:, 1:] = a.cumsum(0).cumsum(1)
    X, Y, todo, n = [0, w], [0, h], [(0, 0, w, h)], 0
    while todo and n < most:
        x0, y0, x1, y1 = todo.pop(0)
        best = None
        for ax, lo, hi, k in ((0, x0, x1, kx), (1, y0, y1, ky)):
            at = np.arange(lo + k, hi - k + 1)
            if not len(at):
                continue
            one = S[y1, at] - S[y0, at] - S[y1, x0] + S[y0, x0] if ax == 0 else S[at, x1] - S[at, x0] - S[y0, x1] + S[y0, x0]
            all_ = S[y1, x1] - S[y0, x1] - S[y1, x0] + S[y0, x0]
            m, t = (at - lo)[:, None], hi - lo
            across = (y1 - y0) if ax == 0 else (x1 - x0)
            d = (((one / m - (all_ - one) / (t - m)) / across) ** 2).sum(1)
            gain = d * (m[:, 0] * (t - m[:, 0]) / t ** 2)
            i = int(gain.argmax())
            if d[i] > least and (best is None or gain[i] > best[0]):
                best = gain[i], ax, int(at[i])
        if best is None:
            continue
        n, (_, ax, c) = n + 1, best
        (X if ax == 0 else Y).append(c)
        todo += [(x0, y0, c, y1), (c, y0, x1, y1)] if ax == 0 else [(x0, y0, x1, c), (x0, c, x1, y1)]
    return joined(X, w, kx), joined(Y, h, ky)


def joined(cuts, whole, k):
    """cuts nearer than k to each other as one; both ends stay"""
    out = []
    for c in sorted(set(cuts) - {0, whole}):
        if out and c - out[-1][-1] < k:
            out[-1].append(c)
        else:
            out.append([c])
    mid = [int(round(np.mean(g))) for g in out]
    return [0] + [m for m in mid if k <= m <= whole - k] + [whole]


def few(c, size, most=3, apart=.2, least=.12):
    """the number of each colour's group, and the mean of each group (linear)"""
    if not len(c):
        return np.zeros(0, int), np.zeros((0, 3))
    q, size = np.sqrt(np.maximum(c, 0)), size.astype(float)
    mid = [np.average(q, 0, size)]
    for _ in range(most - 1):
        d = np.min([np.linalg.norm(q - m, axis=1) for m in mid], 0)
        if (size * (d > apart)).sum() < least * size.sum():
            break
        new = mid + [q[(d * size ** .5).argmax()]]
        for _ in range(6):
            of = np.argmin([np.linalg.norm(q - m, axis=1) for m in new], 0)
            new = [np.average(q[of == i], 0, size[of == i]) if (of == i).any() else new[i] for i in range(len(new))]
        mid = new
    of = np.argmin([np.linalg.norm(q - m, axis=1) for m in mid], 0)
    used, of = np.unique(of, return_inverse=True)
    return of, np.array([np.average(c[of == i], 0, size[of == i]) for i in range(len(used))])


# ---- surfaces

def slopes(tri, uv):
    """how the old coordinates change over the map: n x 2 x 3, and which triangles have any"""
    a, b = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    n = np.cross(a, b)
    l = (n * n).sum(1)
    ok = l > 1e-10
    l = np.maximum(l, 1e-10)[:, None]
    ga, gb = np.cross(b, n) / l, np.cross(n, a) / l
    J = (uv[:, 1] - uv[:, 0])[:, :, None] * ga[:, None] + (uv[:, 2] - uv[:, 0])[:, :, None] * gb[:, None]
    return J, ok & np.isfinite(J).all((1, 2))


def whole(a, b):
    """how far apart two places in a picture are that repeats"""
    d = np.abs(a - b) % 1
    return np.minimum(d, 1 - d)


def surfaces(tri, J, uv0, key):
    """number of the flat surface each triangle belongs to: they share a side, face one way, and the old picture runs on over the side"""
    _, p = np.unique(np.rint(tri.reshape(-1, 3) / .01).astype(np.int64), axis=0, return_inverse=True)
    p = p.reshape(-1, 3)
    f = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    f /= np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-12)
    e = np.sort(np.concatenate([p[:, [0, 1]], p[:, [1, 2]], p[:, [2, 0]]]), 1)
    of, k = np.tile(np.arange(len(p)), 3), e[:, 0] << 32 | e[:, 1]
    o = np.argsort(k, kind='stable')
    same = k[o[1:]] == k[o[:-1]]
    a, b, side = of[o[:-1][same]], of[o[1:][same]], np.repeat(np.arange(3), len(p))[o[:-1][same]]
    mid = (tri[a, side] + tri[a, (side + 1) % 3]) / 2
    at = lambda i: uv0[i] + np.einsum('nij,nj->ni', J[i], mid - tri[i, 0])
    big = np.maximum(np.abs(J[a]).max((1, 2)), 1e-9)
    ok = (key[a] == key[b]) & ((f[a] * f[b]).sum(1) > .9995) & (np.abs(J[a] - J[b]).max((1, 2)) < .02 * big) & (whole(at(a), at(b)).max(1) < .015)
    a, b, to = a[ok], b[ok], np.arange(len(p))
    while len(a):
        low = np.minimum(to[a], to[b])
        new = to.copy()
        np.minimum.at(new, a, low)
        np.minimum.at(new, b, low)
        new = new[new]
        if (new == to).all():
            break
        to = new
    return np.unique(to, return_inverse=True)[1].reshape(-1), f


def strips(what, kind):
    """few rectangles (x0, y0, x1, y1 in fields) that cover exactly the fields of one kind; they may cross each other"""
    on, out = what == kind, []
    if not on.any():
        return out
    left = on.copy()
    for ax in (1, 0):
        full = np.r_[False, on.all(ax), False]
        for a, b in zip(np.flatnonzero(full[1:] & ~full[:-1]), np.flatnonzero(~full[1:] & full[:-1])):
            out.append((0, a, on.shape[1], b) if ax else (a, 0, b, on.shape[0]))
            left[(slice(a, b), slice(None)) if ax else (slice(None), slice(a, b))] = False
    runs = {}
    for y in range(len(left) + 1):
        row = np.r_[False, left[y], False] if y < len(left) else np.zeros(2, bool)
        now = set(zip(np.flatnonzero(row[1:] & ~row[:-1]).tolist(), np.flatnonzero(~row[1:] & row[:-1]).tolist()))
        for r in [r for r in runs if r not in now]:
            out.append((r[0], runs.pop(r), r[1], y))
        for r in now:
            runs.setdefault(r, y)
    return out


def spread(cuts, lo, hi):
    """the cuts of a repeating picture between two places, and the field of the picture that each piece shows"""
    k = np.arange(np.floor(lo), np.ceil(hi) + 1)
    at = (k[:, None] + np.asarray(cuts)[None, :-1]).ravel()
    at = at[(at > lo + 1e-4) & (at < hi - 1e-4)]
    at = np.r_[lo, at, hi]
    return at, np.searchsorted(cuts, (at[1:] + at[:-1]) / 2 % 1, 'right') - 1


def layered(sheet, lo, hi, kx, ky):
    """(what lies below, [(x0, y0, x1, y1, what)] to lay on it, colours) for a piece of a sheet; the base is the one that needs the fewest"""
    xs, ys, what, colours = sheet.plan(kx, ky)
    X, i = spread(xs, lo[0], hi[0])
    Y, j = spread(ys, lo[1], hi[1])
    F = what[np.ix_(j, i)]
    cover = {k: strips(F, k) for k in np.unique(F).tolist()}
    base = max(cover, key=lambda k: (k != SIGN, len(cover[k]), (F == k).sum()))
    return base, [(X[a], Y[b], X[c], Y[d], k) for k, rs in cover.items() if k != base for a, b, c, d in rs], colours


def clipped(poly, box):
    """a convex figure inside a rectangle"""
    for ax, lim, up in ((0, box[0], 1), (0, box[2], -1), (1, box[1], 1), (1, box[3], -1)):
        out = []
        for p, q in zip(poly, poly[1:] + poly[:1]):
            a, b = (p[ax] - lim) * up, (q[ax] - lim) * up
            if a >= 0:
                out.append(p)
            if a * b < 0:
                t = a / (a - b)
                out.append((p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t))
        poly = out
        if len(poly) < 3:
            return []
    return poly


def area2(q):
    x, y = np.array(q).T
    return abs(float((x * np.roll(y, -1) - y * np.roll(x, -1)).sum())) / 2


def area3(t):
    return float(np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum() / 2)


def inside(boxes, flat):
    """the part of each rectangle that lies on a surface given by flat triangles (n x 3 x 2): [(figure, what)]"""
    lo, hi = flat.reshape(-1, 2).min(0), flat.reshape(-1, 2).max(0)
    e, g = flat[:, 1] - flat[:, 0], flat[:, 2] - flat[:, 0]
    size = np.abs(e[:, 0] * g[:, 1] - e[:, 1] * g[:, 0]).sum() / 2
    full, out = size > .999 * np.prod(hi - lo), []
    low, high, T = flat.min(1), flat.max(1), [[tuple(p) for p in t] for t in flat.tolist()]
    for a, b, c, d, k in boxes:
        whole_ = [(a, b), (c, b), (c, d), (a, d)]
        if full:
            out.append((whole_, k))
            continue
        got = [q for i in np.flatnonzero((low[:, 0] < c) & (high[:, 0] > a) & (low[:, 1] < d) & (high[:, 1] > b)) for q in [clipped(T[i], (a, b, c, d))] if len(q) > 2]
        if sum(map(area2, got)) > .998 * (c - a) * (d - b):
            got = [whole_]
        out += [(q, k) for q in got]
    return out


def by_metres(tri, normal, metres):
    """the coordinates of a wall picture: level on walls, the same over neighbours that face the same way"""
    lies = np.abs(normal[:, 2]) > .7
    turn = np.radians(np.round(np.degrees(np.arctan2(normal[:, 1], normal[:, 0])), 1))[:, None]
    u = np.where(lies[:, None], tri[..., 0], np.cos(turn) * tri[..., 1] - np.sin(turn) * tri[..., 0])
    return np.stack([u, np.where(lies[:, None], tri[..., 1], -tri[..., 2])], 2) / metres


def kind_here(name, colour, rough, lines):
    """what a wall is made of: from the name of its sheet if that says it, else from its look there"""
    kind = W.kind_of(name)
    if kind in ('brick', 'blocks', 'ribbed', 'metal', 'planks'):
        return kind
    if lines > .6:
        return 'ribbed'
    r, g, b = np.maximum(colour, 1e-3)
    if r > 1.9 * b and r > 1.25 * g and r < .45 and rough > .12:
        return 'brick'
    if max(r, g, b) < .035:
        return 'panels'
    if kind:
        return kind
    return ('stucco', 'panels', 'concrete')[int(hashlib.sha1(name.encode()).hexdigest(), 16) % 3] if max(r, g, b) < 1.5 * min(r, g, b) else 'stucco'


def merged(entries, slots):
    """which entry each (kind, colour, area) goes with, so that at most `slots` are left: the least loss of colour, by area"""
    n = len(entries)
    to, kind, q, a = np.arange(n), [e[0] for e in entries], np.array([np.sqrt(e[1]) for e in entries]).reshape(-1, 3), np.array([e[2] for e in entries], float) + 1e-6
    alive = list(range(n))
    if n > 220:                                      # many small ones first
        big = np.argsort(-a, kind='stable')[:220]
        kinds = np.unique(kind, return_inverse=True)[1]
        for i in np.setdiff1d(np.arange(n), big).tolist():
            to[i] = big[(((q[big] - q[i]) ** 2).sum(1) + .03 * (kinds[big] != kinds[i])).argmin()]
        np.add.at(a, to[to != np.arange(n)], a[to != np.arange(n)])
        alive = sorted(big.tolist())
    while len(alive) > max(slots, 1):
        i = np.array(alive)
        cost = ((q[i][:, None] - q[i][None]) ** 2).sum(2) + .03 * (np.array([kind[k] for k in i])[:, None] != np.array([kind[k] for k in i])[None])
        cost *= a[i][:, None] * a[i][None] / (a[i][:, None] + a[i][None])
        np.fill_diagonal(cost, np.inf)
        x, y = np.unravel_index(cost.argmin(), cost.shape)
        x, y = (i[x], i[y]) if a[i[x]] >= a[i[y]] else (i[y], i[x])
        q[x] = (q[x] * a[x] + q[y] * a[y]) / (a[x] + a[y])
        a[x] += a[y]
        to[y] = x
        alive.remove(y)
    while (to[to] != to).any():
        to = to[to]
    return to, {int(i): (kind[i], q[i] ** 2) for i in alive}


# ---- one file

def start(settings, matches, mats, work, out, write, first):
    global A, DW, ZDR, D, L, MATCH, MATS, WORK, OUT, WRITE, FIRST, SHEETS, WORE, PLACES, OWN, BY
    import ls_drawn as D
    import ls_rage9 as L
    A = json.load(open(settings))
    DW, ZDR = L.tools(A['vise'])
    MATCH, MATS = pickle.load(open(matches, 'rb')), json.load(open(mats))
    BY = {m['dif'][0]: i for i, m in enumerate(MATS)}
    WORK, OUT, WRITE, FIRST = work, out, write, first
    SHEETS, WORE, PLACES, OWN = pickle.load(open(work + '/sheets.pkl', 'rb'))


@functools.lru_cache(400)
def sheet(key):
    return Sheet(SHEETS[key], SEEN.get(key)) if SHEETS.get(key, {}).get('file') else None


def own_look(key, consts):
    """(pictures, numbers) that a part wears to show this old picture itself"""
    m, q = OWN[key], list(struct.unpack('<60f', consts))
    for i, v in {**m['numbers'], 40: 1.0, 41: 1.0, 42: 1.0}.items():
        q[int(i)] = v
    return {k: tuple(m[w]) for k, w in ((W.DIFFUSE, 'dif'), (W.SHINE, 'spec'), (W.BUMP, 'bump'), (W.GRAIN, 'detail'))}, struct.pack('<60f', *q)


@functools.lru_cache(300)
def old_parts(model):
    """{picture: (corners n x 3 x 3, coordinates n x 3 x 2)} of an old model"""
    out = {}
    for name, img, pos, _, uv, t in L.model_parts(f'{A["blocks"]}/glb/{model}.glb'):
        k = hashlib.sha1(img).hexdigest() if img else name.lower()
        if k in SHEETS and len(t):
            out.setdefault(k, []).append((pos[t].astype(float), np.nan_to_num(uv[t].astype(float))))
    return {k: tuple(np.concatenate(x) for x in zip(*v)) for k, v in out.items()}


def old_ones(keys, lo, hi):
    """(corners in the map, coordinates, number of the key) of the old triangles that wore these pictures in a box"""
    from ls_buildings import OFFSET, turn
    T, U, K = [np.zeros((0, 3, 3))], [np.zeros((0, 3, 2))], [np.zeros(0, int)]
    for n, key in enumerate(keys):
        for model in WORE.get(key, ()):
            for at in PLACES[model]:
                c, reach = np.array(at[:3]) + OFFSET, PLACES[model, 'reach'] * (max(at[7:9]) if len(at) > 8 else 1)
                if (c + reach < lo).any() or (c - reach > hi).any():
                    continue
                t, uv = old_parts(model)[key]
                t = (t * (np.array([at[7], at[7], at[8]]) if len(at) > 8 else 1.0)) @ turn(at[3:7]).T + c
                ok = (t.max(1) > lo - .1).all(1) & (t.min(1) < hi + .1).all(1)
                T.append(t[ok]), U.append(uv[ok]), K.append(np.full(ok.sum(), n))
    return np.concatenate(T), np.concatenate(U), np.concatenate(K)


def lies_on(tris, at, off, size=.5):
    """the old triangle that each point lies on, or -1"""
    from ls_soft_ground import Finder, key
    find = Finder(np.zeros((0, 3, 3)))
    find.t, find.size = tris, size
    want = np.unique(key(np.floor(at / size)))
    want = np.unique(np.concatenate([want + (a << 42) + (b << 21) + c for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)]))
    inside_ = np.flatnonzero((tris.max(1) > at.min(0) - 1).all(1) & (tris.min(1) < at.max(0) + 1).all(1)) if len(at) else np.zeros(0, int)
    t = tris[inside_]
    n = np.ceil(np.max([np.linalg.norm(t[:, i] - t[:, i - 1], axis=1) for i in range(3)], 0) / (.8 * size)).astype(int).clip(1) if len(t) else np.zeros(0, int)
    n = np.where(n > 8, 2 ** np.ceil(np.log2(np.maximum(n, 1))).astype(int), 8)
    found = [np.zeros((0, 2), np.int64)]
    for m in np.unique(n).tolist():
        i, j = np.meshgrid(np.arange(m + 1), np.arange(m + 1), indexing='ij')
        i, j = i[i + j <= m] / m, j[i + j <= m] / m
        g, mine = np.stack([1 - i - j, i, j], 1), np.flatnonzero(n == m)
        for part in np.array_split(mine, max(1, len(mine) * len(g) // 500000)):
            k = key(np.floor(np.einsum('sk,tkc->tsc', g, t[part]).reshape(-1, 3) / size))
            p = np.searchsorted(want, k).clip(0, len(want) - 1)
            ok = want[p] == k
            found.append(np.unique(np.stack([k, np.repeat(inside_[part], len(g))], 1)[ok], axis=0))
    u = np.concatenate(found)
    u = u[np.argsort(u[:, 0], kind='stable')]
    find.k, find.i = u[:, 0], u[:, 1]
    return find.on(at, off)[0]


SPOT = np.array([(a + 1 / 3, b + 1 / 3, 6 - 2 / 3 - a - b) for a in range(6) for b in range(6 - a)]) / 6


def share(t, uv, sh):
    """of each triangle the share of pane and of sign, colour of its wall, roughness, lines; means over spots"""
    j, i = sh.at(np.einsum('sk,tkc->tsc', SPOT, uv))
    pane, sign = sh.pane[j, i], sh.sign[j, i]
    own = ~pane & ~sign
    n = np.maximum(own.sum(1), 1e-9)[:, None]
    return pane.mean(1), sign.mean(1), (sh.colour[j, i] * own[..., None]).sum(1) / n, sh.rough[j, i].mean(1), sh.lines[j, i].mean(1)


def divided(t, nrm, uv, key, sizes, tally):
    """what each triangle becomes, and what is laid on: lists of (triangles, normals, what, old coordinates). what: PANE, ('sign', key) or (kind, colour, name)"""
    lift, thin, small = sizes
    sh = sheet(key)
    J, ok = slopes(t, uv)
    of, face = surfaces(t, J, uv[:, 0], np.zeros(len(t), int))
    size = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) / 2
    pane, sign, colour, rough, lines = share(t, uv, sh)
    m = of.max() + 1
    total = np.maximum(np.bincount(of, size, m), 1e-9)
    mean = lambda x, w=size: np.bincount(of, w * x, m) / np.maximum(np.bincount(of, w, m), 1e-12)
    wall_w = size * np.maximum(1 - pane - sign, 1e-9)
    P, S, C = mean(pane), mean(sign), np.stack([mean(colour[:, i], wall_w) for i in range(3)], 1)
    R, E = mean(rough), mean(lines)
    order = np.argsort(of, kind='stable')
    groups = np.split(order, np.flatnonzero(np.diff(of[order])) + 1)
    out = []
    if sh.how == 'open':
        tally['open'] += float(size.sum())
        return [(t, nrm, PANE, uv)]
    gather = collections.defaultdict(list)
    for s, g in enumerate(groups):
        a, look = total[s], lambda c: (kind_here(sh.name, c, R[s], E[s]), tuple(np.round(c, 4).tolist()), sh.name)
        if sh.how == 'old':
            tally['far view or poster, old picture'] += a
            gather['sign', key].append(g)
            continue
        if S[s] > .6:
            tally['sign'] += a
            tally['sign at', key] += a
            gather['sign', key].append(g)
            continue
        if (min(P[s], 1 - P[s]) > CLEAN or S[s] > CLEAN) and a > small and ok[g].all():
            got = cut_up(t[g], face[g], J[g], uv[g], sh, a, lift, thin)
            if got:
                base, over, colours, parts = got
                name = lambda k: PANE if k == PANE else ('sign', key) if k == SIGN else look(colours[k - WALL])
                gather[name(base)].append(g)
                for k, (q, old) in over.items():
                    out.append((q, np.broadcast_to(face[g[0]], q.shape), name(k), old))
                for k, v in parts.items():
                    if k == SIGN:
                        tally['sign'] += v
                        tally['sign at', key] += v
                    else:
                        tally['window' if k == PANE else 'wall', sh.how] += v
                tally['cut'] += 1
                continue
            tally['too dear'] += a
        if P[s] > .5:
            tally['window', sh.how] += a
            gather[PANE].append(g)
        else:
            tally['wall', sh.how] += a
            gather[look(C[s])].append(g)
    for what, gs in gather.items():
        g = np.concatenate(gs)
        out.append((t[g], nrm[g], what, uv[g]))
    return out


def cut_up(t, face, J, uv, sh, area, lift, thin):
    """(what the surface itself becomes, {what: triangles laid on it}, colours of the walls, {what: area}) or None"""
    i = int(np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).argmax())
    J, p0, u0, n = J[i], t[i, 0], uv[i, 0], face[i]
    flat = u0 + (t - p0) @ J.T
    if whole(flat, uv).max() > .04 or np.abs((t - p0) @ n).max() > .05:
        return None
    g = J @ J.T
    if np.linalg.det(g) < 1e-3 * g[0, 0] * g[1, 1] or np.linalg.det(g) <= 0:
        return None
    back = J.T @ np.linalg.inv(g)                     # from the picture to the map
    mu, mv = np.linalg.norm(back, axis=0)             # metres of one whole picture
    lo, hi = flat.reshape(-1, 2).min(0), flat.reshape(-1, 2).max(0)
    h, w = sh.pane.shape
    step = lambda m, n_: int(min(n_ // 3, 2 ** np.ceil(np.log2(max(1.0, thin / m * n_)))))
    kx, ky = max(step(mu, w), 2), max(step(mv, h), 2)
    for _ in range(3):
        if (hi[0] - lo[0]) * (hi[1] - lo[1]) * 400 > 4e6:
            return None
        base, boxes, colours = layered(sh, lo, hi, kx, ky)
        boxes = [b for b in boxes if (b[2] - b[0]) * mu > .04 and (b[3] - b[1]) * mv > .04]
        if len(boxes) * 2 <= max(DEAR * area, 24):
            break
        kx, ky = min(2 * kx, w // 3), min(2 * ky, h // 3)
    else:
        return None
    if not boxes:
        return base, {}, colours, {base: area}
    over = collections.defaultdict(list)
    for q, k in inside(boxes, flat):
        q = np.array(q)
        p = p0 + (q - u0) @ back.T + n * lift
        if (np.cross(p[1] - p[0], p[2] - p[0]) @ n) < 0:
            p, q = p[::-1], q[::-1]
        over[k] += [(p[[0, a, a + 1]], q[[0, a, a + 1]]) for a in range(1, len(p) - 1)]
    over = {k: tuple(np.array(x) for x in zip(*v)) for k, v in over.items()}
    X, a = spread(sh.plan(kx, ky)[0], lo[0], hi[0])
    Y, b = spread(sh.plan(kx, ky)[1], lo[1], hi[1])
    F, size = sh.plan(kx, ky)[2][np.ix_(b, a)], np.outer(np.diff(Y), np.diff(X))
    return base, over, colours, {k: area * float(size[F == k].sum() / size.sum()) for k in np.unique(F).tolist()}


def one(f):
    """one file, or what went wrong with it"""
    try:
        return worked_out(f)
    except Exception as e:                           # the others go on; main says which one and stays red
        return f, collections.Counter({('failed', f'{f}: {e!r}'): 1}), False, (0, 0)


def worked_out(f):
    """works out one file; (name, numbers, rows of matches, sizes)"""
    raw = open(f'{A["pieces"]}/{f}', 'rb').read()
    r = ZDR.Resource(raw[16:], struct.unpack_from('<I', raw, 8)[0] & 0x7FFFFFF0)
    was = r.gfx
    if FIRST and os.path.exists(f'{FIRST}/{f}'):
        old = open(f'{FIRST}/{f}', 'rb').read()
        was = ZDR.Resource(old[16:], struct.unpack_from('<I', old, 8)[0] & 0x7FFFFFF0).gfx
    at_all = [r.sp(r.sp(0x30) + 8 * i) for i in range(struct.unpack_from('<H', r.sys, 0x38)[0])] if f.endswith('.zdd') else [0]
    tally, new, rows = collections.Counter(), {}, []
    for p, (place, parts) in zip(at_all, MATCH['files'][f]):
        rows.append((place, model(r, p, place, parts, was, FAR if 'lsd_' in f else NEAR, tally, new) if place is not None else parts))
    if not new:
        return f, tally, rows, None
    lists = [(b.data, b.data + b.count * b.stride) for p in at_all for lod in ZDR.Drawable(r, p).lods for m in lod or () for g in m.geometries for b in (g.vb, g.ib)]
    if len(pictures(raw[:16] + r.sys)) > 480:          # as many as the game is asked for at once
        for p in at_all:
            fewer_pictures(r, p, new)
    data = laid_again(raw, r, new, lists)
    if WRITE:
        os.makedirs(OUT, exist_ok=True)
        with open(f'{OUT}/{f}', 'wb') as o:
            o.write(data)
    return f, tally, rows, (len(raw), len(data))


def model(r, p, place, parts, was, sizes, tally, new):
    """one model of a file: fills `new` {part: its mesh} and the materials in r; its rows of matches"""
    d, place, it = ZDR.Drawable(r, p), np.array(place, float), iter(parts)
    shaders, all_, spare, todo, walls, signs = r.sp(d.group + 16), [], [], [], [], {}
    mod = next(l for l in d.lods if l)[0]
    for i, (g, s) in enumerate(zip(mod.geometries, mod.shaders)):
        t = D.corners(bytes(r.gfx[g.ib.data:g.ib.data + g.ib.count * g.ib.stride]))
        t0 = D.corners(bytes(was[g.ib.data:g.ib.data + g.ib.count * g.ib.stride])) if was is not r.gfx else t
        h = r.sp(shaders + 8 * s)
        rec = DW.texture_records(r, h)
        plain = d.shader_names[s] == W.SHADER and not r.sys[h + 0x39] and all(rec.get(k) is not None for k in (W.DIFFUSE, W.SHINE, W.BUMP, W.GRAIN)) and tuple((a, e) for a, _, _, e in g.slots) == L.PLAIN_LAYOUT and mod.shaders.count(s) == 1
        if not any(x[0] == 0 for x in g.slots):
            continue
        if len(t) < 2 and len(t0) < 2:
            if plain:
                spare.append(i)
            continue
        row = next(it)
        now = ZDR.u64(r.sys, rec[W.DIFFUSE] + 8) if rec.get(W.DIFFUSE) is not None else row[0]
        glass, row = row[0] == GLASS == now, (now, *row[1:])       # some have been put right since the matches were made
        all_.append([i, row, len(t)])
        tally['triangles before'] += len(t)
        if len(t) < 2 or not row[1]:
            continue
        key, name = max(row[1], key=row[1].get)
        if row[0] != GLASS and row[0] not in BY and plain and key in SHEETS and row[1][key, name] > .99 * sum(row[1].values()):
            signs.setdefault(key, i)
        if glass and plain and key in MATCH['sheets'] and not W.no_window(name, MATCH['colours'].get(key)) and not W.BEHIND.search(name):
            todo.append((i, t, [k for k, _ in row[1] if k in SHEETS]))
    if not todo:
        tally['triangles after'] += sum(x[2] for x in all_)
        return [x[1] for x in all_ if x[2] > 1]
    got, rest = [], []
    V = {i: vertices(r, mod.geometries[i]) for i, *_ in todo}
    lo, hi = np.min([v[0].min(0) for v in V.values()], 0) + place, np.max([v[0].max(0) for v in V.values()], 0) + place
    keys = sorted({k for *_, ks in todo for k in ks})
    T, U, K = old_ones(keys, lo, hi)
    for i, t, ks in todo:
        v, nrm, uv = V[i]
        x, near = v[t] + place, np.isin(K, [keys.index(k) for k in ks])
        size = np.linalg.norm(np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), axis=1) / 2
        k = lies_on(T[near], x.mean(1), .035)
        k = np.where(k >= 0, np.flatnonzero(near)[k] if near.any() else -1, -1)
        for n in np.unique(K[k[k >= 0]]).tolist():
            m = (k >= 0) & (K[np.maximum(k, 0)] == n)
            J, ok = slopes(T[k[m]], U[k[m]])
            here = U[k[m]][:, :1] + np.einsum('nij,nkj->nki', J, x[m] - T[k[m]][:, :1])
            if keys[n] in MATCH['sheets'] and sheet(keys[n]) is not None:
                got += divided(x[m], nrm[t[m]], here, keys[n], sizes, tally)
            else:
                rest.append((i, t[m]))
                tally['open'] += float(size[m].sum())
        if (k < 0).any():
            rest.append((i, t[k < 0]))
            tally['no match'] += float(size[k < 0].sum())
    return put(r, d, mod, shaders, place, all_, spare, todo, V, got, rest, signs, tally, new)


def vertices(r, g):
    """(corners, normals, coordinates) of a part"""
    n, at, slots = D._vertices(g), g.vb.data, {s: o for s, o, _, _ in g.slots}
    q = np.frombuffer(r.gfx, '<u4', n, at + slots[4]).astype(np.int64)
    x, y = ((q >> s & 1023) / 1023 * 2 - 1 for s in (0, 10))
    z = 1 - np.abs(x) - np.abs(y)
    k = np.maximum(-z, 0)
    nrm = np.stack([x - np.where(x >= 0, k, -k), y - np.where(y >= 0, k, -k), z], 1)
    return D.positions(r.gfx, at, n, slots[0]), nrm / np.linalg.norm(nrm, axis=1, keepdims=True), np.frombuffer(r.gfx, '<i2', 2 * n, at + slots[28]).reshape(-1, 2) / 32767 * 4


def mesh(t, nrm, metres, place):
    """corners, normals, coordinates and triangles of a wall or pane laid out by metres"""
    f = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    f /= np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-12)
    return L.fit_uvs((t - place).reshape(-1, 3), nrm.reshape(-1, 3), by_metres(t, f, metres).reshape(-1, 2), np.arange(3 * len(t)).reshape(-1, 3))


def together(ms):
    base = np.cumsum([0] + [len(m[0]) for m in ms[:-1]])
    return tuple(np.concatenate([m[k] for m in ms]) for k in range(3)) + (np.concatenate([m[3] + b for m, b in zip(ms, base)]),)


def halves(m):
    """a mesh as parts that each fit one list of corners"""
    if not len(m[3]):                                # nothing but slivers
        return []
    if len(m[0]) <= MOST and len(m[3]) <= FULL // 2:
        return [m]
    return [(p, n, u, t) for p, n, u, t in L.split_big(*m, limit=2 * min(MOST // 2, 20000))]


def put(r, d, mod, shaders, place, all_, spare, todo, V, got, rest, signs, tally, new):
    """gives what was worked out to the parts there are"""
    glass = [(V[i][0][t], V[i][1][t], V[i][2][t]) for i, t in rest]
    M = [tuple(x.reshape(-1, x.shape[-1]) for x in g) + (np.arange(3 * len(g[0])).reshape(-1, 3),) for g in glass if len(g[0])]
    walls, sign = collections.defaultdict(list), collections.defaultdict(list)
    for t, n, what, uv in got:
        if what == PANE:
            M.append(mesh(t, n, 4.0, place))
        elif what[0] == 'sign':
            sign[what[1]].append((t, n, uv))
        else:
            walls[what].append((t, n))
    free, grown, boards = [i for i, *_ in todo], {}, []
    for key, v in sorted(sign.items(), key=lambda e: -sum(area3(t) for t, _, _ in e[1])):    # the old picture, where the game has it for some other part
        t, n, uv = (np.concatenate(x) for x in zip(*v))
        size = area3(t)
        m = L.fit_uvs((t - place).reshape(-1, 3), n.reshape(-1, 3), uv.reshape(-1, 2), np.arange(3 * len(t)).reshape(-1, 3))
        if not len(m[3]):
            continue
        i = signs.get(key)
        if i is not None:
            g = mod.geometries[i]
            m = together([(*vertices(r, g), D.corners(bytes(r.gfx[g.ib.data:g.ib.data + g.ib.count * g.ib.stride]))), m])
        if i is not None and len(m[0]) <= MOST and len(m[3]) <= FULL // 2:
            new[g.at], grown[i] = (mod, i, m), m
            tally['sign old picture'] += size
        elif i is None and len(m[0]) <= MOST and key in OWN and len(boards) < (len(free) + len(spare)) // 2 and size > 1:
            boards.append((key, m))
            tally['sign old picture'] += size
        else:
            M.append(mesh(t, n, 4.0, place))
            tally['sign stays glass'] += size
    slots = free + spare
    if len(slots) - len(boards) < 2 and M and walls:   # one part for both: the greater has it
        lost, held = sum(area3(t) for v in walls.values() for t, _ in v), sum(area3(m[0][m[3]]) for m in M)
        if lost > held:
            walls[max(walls, key=lambda w: sum(area3(t) for t, _ in walls[w]))] += [((m[0] + place)[m[3]], m[1][m[3]]) for m in M]
            M = []
        else:
            M += [mesh(t, n, 4.0, place) for v in walls.values() for t, n in v]
            walls.clear()
        tally['no part for it: ' + ('window became wall' if lost > held else 'wall stays glass')] += min(lost, held)
    panes = halves(welded(together(M))) if M else []
    names = list(walls)
    size = {w: sum(area3(t) for t, _ in walls[w]) for w in names}
    room = len(slots) - len(panes) - len(boards)
    while True:
        to, left = merged([(w[0], w[1], size[w]) for w in names], room) if names else ([], {})
        made = []
        for i, (kind, colour) in left.items():
            own = [w for w, j in zip(names, to) if j == i]
            name = max(own, key=size.get)[2]
            kind, number = W.choose(name, kind, np.maximum(colour, .004), MATS)
            t, n = (np.concatenate(x) for x in zip(*(v for w in own for v in walls[w])))
            made += [(number, kind, colour, m) for m in halves(mesh(t, n, W.KINDS[kind][1], place))]
        if len(made) + len(panes) + len(boards) <= len(slots) or room <= 1:
            break
        room -= 1
    if len(made) + len(panes) + len(boards) > len(slots):
        raise ValueError('no room for the walls')
    h0 = r.sp(shaders + 8 * mod.shaders[free[0]])
    consts = bytes(r.sys[r.sp(h0 + 8) + 8:r.sp(h0 + 8) + 248])
    first = DW.texture_records(r, h0)
    pane = {k: (ZDR.u64(r.sys, first[k] + 8), ZDR.u32(r.sys, first[k] - 8)) for k in (W.DIFFUSE, W.SHINE, W.BUMP, W.GRAIN)}
    done = {i: (GLASS, None) for i in free}
    for i, what in zip(slots, [(None, None, None, m) for m in panes] + [(None, key, None, m) for key, m in boards] + made):
        number, kind, colour, m = what
        looks, q = pane, consts
        if number is not None:
            looks, q = look_of(number, kind, colour, consts)
        elif kind is not None:
            looks, q = own_look(kind, consts)
        h = wear(r, shaders, mod.shaders[i], looks)
        r.sys[r.sp(h + 8) + 8:r.sp(h + 8) + 248] = q
        new[mod.geometries[i].at] = mod, i, m
        done[i] = looks[W.DIFFUSE][0], m
        tally['triangles of walls' if number is not None else 'triangles of panes'] += len(m[3])
    for i in spare:                                  # an empty part asks for no picture of its own: a file may only have so many
        if i not in done:
            wear(r, shaders, mod.shaders[i], pane)
    for i in free:
        if done[i][1] is None:
            new[mod.geometries[i].at] = mod, i, None
    out = []
    for i, row, n in sorted(all_ + [[i, None, 0] for i in spare if i in done], key=lambda x: x[0]):
        if i in done:
            if done[i][1] is None:
                continue
            p, t = done[i][1][0], done[i][1][3]
            a = float(np.linalg.norm(np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]), axis=1).sum() / 2)
            row, n = (done[i][0], {('facade', 'facade'): a}, a), len(t)
            if n < 2:
                continue
        elif i in grown:
            n = len(grown[i][3])
        elif n < 2:
            continue
        tally['triangles after'] += n
        out.append(row)
    return out


def fewer_pictures(r, p, new):
    """empty parts of a model name the pictures that parts with something in them have anyway"""
    d = ZDR.Drawable(r, p)
    shaders, full, seen = r.sp(d.group + 16), set(), {}
    for mod in (m for lod in d.lods for m in lod or ()):
        for g, s in zip(mod.geometries, mod.shaders):
            m = new[g.at][2] if g.at in new else None
            n = (len(m[3]) if m else 0) if g.at in new else len(D.corners(bytes(r.gfx[g.ib.data:g.ib.data + g.ib.count * g.ib.stride])))
            full |= {s} if n > 1 else set()
    for s in sorted(full):
        for k, at in DW.texture_records(r, r.sp(shaders + 8 * s)).items():
            if at is not None:
                seen.setdefault(k, (ZDR.u64(r.sys, at + 8), ZDR.u32(r.sys, at - 8)))
    for s in set(range(d.shader_count)) - full:
        for k, at in DW.texture_records(r, r.sp(shaders + 8 * s)).items():
            if at is not None and k in seen:
                struct.pack_into('<Q', r.sys, at + 8, seen[k][0])
                struct.pack_into('<I', r.sys, at - 8, seen[k][1])


def wear(r, shaders, s, looks):
    """gives a material its pictures; where it is"""
    h = r.sp(shaders + 8 * s)
    rec = DW.texture_records(r, h)
    for k, (key, short) in looks.items():
        struct.pack_into('<Q', r.sys, rec[k] + 8, key)
        struct.pack_into('<I', r.sys, rec[k] - 8, short)
    return h


def welded(m):
    """the same mesh with each corner once"""
    p, n, u, t = m
    _, i, inv = np.unique(np.concatenate([np.round(p, 4), np.round(n, 3), np.round(u, 5)], 1), axis=0, return_index=True, return_inverse=True)
    return p[i], n[i], u[i], inv.reshape(-1)[t]


def look_of(number, kind, colour, consts):
    """({slot: (picture, its short name)}, numbers) of a native wall material in a colour"""
    m, q = MATS[number], list(struct.unpack('<60f', consts))
    looks = {k: tuple(W.MATT if W.KINDS[kind][2] and w == 'spec' else m[w]) for k, w in ((W.DIFFUSE, 'dif'), (W.SHINE, 'spec'), (W.BUMP, 'bump'), (W.GRAIN, 'detail'))}
    stock = struct.unpack('<60f', bytes.fromhex(m['consts']))
    q[3], q[44:48] = stock[3], stock[44:48]
    q[39] = 1.0                              # without it the tint does not show
    q[40:43] = np.clip(np.asarray(colour) / np.maximum(W.linear(m['mean']), .003), .02, 1.0).tolist()
    return looks, struct.pack('<60f', *q)


def within(at, lists):
    """which addresses lie inside a list and not at its start: these are numbers that only look like one"""
    lists = np.array(sorted(lists), np.int64).reshape(-1, 2)
    at = np.asarray(at).astype(np.int64)
    k = np.searchsorted(lists[:, 0], at, 'right') - 1
    return (k >= 0) & (at > lists[k, 0]) & (at < lists[k, 1]) if len(lists) else np.zeros(len(at), bool)


def laid_again(raw, r, new, lists):
    """the file with the new meshes: writes their lists of corners and the numbers that describe them, and lays the big part out again"""
    blob, touched = {}, {}
    for mod, i, m in new.values():
        g = mod.geometries[i]
        ball = r.sp(mod.at + 24)
        if m is None:
            x = np.frombuffer(bytes(r.sys[ball + 32 * (i + 1):ball + 32 * (i + 1) + 32]), '<f4')
            c = (x[:3] + x[4:7]) / 2
            m = np.tile(c, (3, 1)), np.tile([0., 1, 0], (3, 1)), np.zeros((3, 2)), np.array([[0, 1, 2]])
        n = L.NMesh(*m)
        head = r.gfx[g.vb.data:g.vb.data + 128]
        shade = {s: bytes(r.gfx[g.vb.data + o:g.vb.data + o + z]) for s, o, z, e in g.slots if e == 28 and z == 4 or s == 29}
        vb, offsets, words = L._vertex_buffer(head, g.slots, n, shade)
        ib, clusters, tris, refs = DW.index_buffer(n)
        for s, o in offsets.items():
            struct.pack_into('<I', r.sys, g.format + 4 * s, o)
        struct.pack_into('<I', r.sys, g.format + 0x138, len(m[0]) << 10 | words << 4 | g.flags & 0xF)
        struct.pack_into('<I', r.sys, g.vb_at + 8, len(vb) // 4)
        struct.pack_into('<I', r.sys, g.ib_at + 8, len(ib) // 4)
        struct.pack_into('<II', r.sys, g.desc + 8, clusters | tris << 16, refs << 8)
        struct.pack_into('<Q', r.sys, g.at + 48, DW.fnv64(vb[:4096] + ib[:4096]) & ~0xFF)
        blob[g.vb.data], blob[g.ib.data] = vb, ib
        DW.write_box(r.sys, ball + 32 * (i + 1), *n.bounds())
        touched[mod.at] = mod, ball
    for mod, ball in touched.values():
        x = np.frombuffer(bytes(r.sys[ball + 32:ball + 32 * (len(mod.geometries) + 1)]), '<f4').reshape(-1, 8)
        DW.write_box(r.sys, ball, x[:, :3].min(0).tolist(), x[:, 4:7].max(0).tolist())
    q = np.frombuffer(raw[16:16 + len(r.sys)], '<u8')      # as it was: none of the new numbers can be taken for an address
    where = np.flatnonzero((q >= ZDR.GFX) & (q < ZDR.GFX + len(r.gfx)))
    where = where[~within(q[where] - np.uint64(ZDR.GFX), lists)]
    starts = np.unique(q[where] - np.uint64(ZDR.GFX)).astype(np.int64).tolist()
    gfx, to = bytearray(), {}
    for k, s in enumerate(starts):
        gfx += bytes(-len(gfx) % 256)
        to[s] = len(gfx)
        gfx += blob[s] if s in blob else r.gfx[s:starts[k + 1] if k + 1 < len(starts) else len(r.gfx)]
    for o in where.tolist():
        struct.pack_into('<Q', r.sys, 8 * o, ZDR.GFX + to[int(q[o]) - ZDR.GFX])
    sys_flags, gfx_flags = struct.unpack_from('<2I', raw, 8)
    return resource(r.sys, gfx, sys_flags, gfx_flags)


def resource(system, gfx, sys_flags, gfx_flags):
    import rsc8
    pages = struct.unpack_from('<Q', system, 8)[0] - ZDR.SYS
    if 0 <= pages < len(system):                      # how each half is cut into pages
        system[pages + 9] = 1 if len(gfx) <= 65536 else 2
    return rsc8.resource(system, gfx, sys_flags, gfx_flags)


# ---- looking up the old pictures

def textures(path):
    """{name: (width, height, format, points)} of the pictures that an old model carries itself"""
    b = open(path, 'rb').read()
    flag = struct.unpack_from('<I', b, 8)[0]
    d = zlib.decompress(b[16:], -15)
    size = sum(((flag >> s) & m) * k for s, m, k in ((27, 1, 1), (26, 1, 2), (25, 1, 4), (24, 1, 8), (17, 127, 16), (11, 63, 32), (7, 15, 64), (5, 3, 128), (4, 1, 256))) * (0x200 << (flag & 15))
    at = lambda p: (p & 0xFFFFFFF) + (0 if p >> 28 == 5 else size)
    u = lambda o, t: struct.unpack_from('<' + t, d, o)[0]
    group = u(0x10, 'Q')
    book = u(at(group) + 8, 'Q') if group else 0
    out = {}
    for i in range(u(at(book) + 0x38, 'H') if book else 0):
        x = at(u(at(u(at(book) + 0x30, 'Q')) + 8 * i, 'Q'))
        name = at(u(x + 0x28, 'Q'))
        w, h, _, _, form = struct.unpack_from('<HHHHI', d, x + 0x50)
        p, unit = at(u(x + 0x70, 'Q')), 8 if form in (0x31545844, 0x31495441) else 16
        out[d[name:d.index(0, name)].decode('latin-1').lower()] = w, h, form, d[p:p + max(1, w // 4) * max(1, h // 4) * unit]
    return out


def picture(w, h, form, points):
    from PIL import Image
    head = b'DDS ' + struct.pack('<7I44x', 124, 0x1007, h, w, len(points), 0, 1) + struct.pack('<II4s5I', 32, 4, struct.pack('<I', form), 0, 0, 0, 0, 0) + struct.pack('<5I', 0x1000, 0, 0, 0, 0)
    return Image.open(io.BytesIO(head + points))


def worn(job):
    """the sheets on one old model: (model, {key: name}, how far it reaches); its own pictures are written to the work folder"""
    import ls_rage9 as R
    s, keys, glb, work = job
    out, far = {}, 0.0
    try:
        for name, img, pos, _, _, t in R.model_parts(glb):
            k = hashlib.sha1(img).hexdigest() if img else name.lower()
            far = max(far, float(np.linalg.norm(pos, axis=1).max()) if len(pos) else 0)
            if k in keys and len(t):
                out[k] = name.lower()
                if img and not os.path.exists(f'{work}/pictures/{k}.png'):
                    with open(f'{work}/pictures/{k}.{os.getpid()}', 'wb') as f:
                        f.write(img)
                    os.replace(f'{work}/pictures/{k}.{os.getpid()}', f'{work}/pictures/{k}.png')
    except (OSError, ValueError, KeyError):
        pass
    return s, out, far


def look(settings, matches, ours, work):
    from ls_buildings import SKIP_MODEL
    a, m = json.load(open(settings)), pickle.load(open(matches, 'rb'))
    os.makedirs(work + '/pictures', exist_ok=True)
    os.makedirs(work + '/shine', exist_ok=True)
    keys = frozenset(k for g in m['files'].values() for _, rows in g for pic, old, _ in rows if pic == GLASS for k, _ in old if k in m['sheets'])
    places = {}
    for f in glob.glob(a['blocks'] + '/blocks_*.json'):
        for v in json.load(open(f)).values():
            for s, _, at in v:
                if not SKIP_MODEL.search(s):
                    places.setdefault(s, set()).update(map(tuple, at))
    sheets, wore, keep = {}, collections.defaultdict(list), {}
    with ProcessPoolExecutor(a.get('jobs', 5)) as ex:
        for s, got, far in ex.map(worn, ((s, keys, f'{a["blocks"]}/glb/{s}.glb', work) for s in places), chunksize=40):
            for k, name in got.items():
                sheets.setdefault(k, dict(name=name, file=None, shine=None))
                wore[k].append(s)
                keep[s], keep[s, 'reach'] = sorted(places[s]), far
    files = {os.path.basename(f)[:-4].lower(): f.replace('\\', '/') for f in glob.glob(a['blocks'] + '/ytd/*/*.png')}
    shaders = json.load(open(a['shaders']))
    for k, e in sheets.items():
        own = f'{work}/pictures/{k}.png'
        e['file'] = own if os.path.exists(own) else files.get(e['name'])
        names = [n for n, _ in collections.Counter(p.get('specsampler') for s in wore[k] for _, p in shaders.get(s, ()) if p.get('diffusesampler') == e['name']).most_common() if n]
        e['shine'] = next((files[n] for n in names if n in files), None)
        for s in wore[k][:6] if names and not e['shine'] else ():
            try:
                have = textures(f'{a["raw"]}/{s}.ydr')
                n = next(n for n in names if n in have)
                picture(*have[n]).convert('RGB').save(f'{work}/shine/{k}.png')
            except (OSError, StopIteration, ValueError, struct.error, NotImplementedError):
                continue
            e['shine'] = f'{work}/shine/{k}.png'
            break
    table = json.load(open(ours, encoding='utf8'))
    own = {k: table['table'][table['use'][k]] for k in sheets if table['use'].get(k, -1) != -1 and table['table'][table['use'][k]].get('own')}
    pickle.dump((sheets, dict(wore), keep, own), open(work + '/sheets.pkl', 'wb'))
    print(len(keys), 'sheets,', sum(bool(e['file']) for e in sheets.values()), 'pictures found,', sum(bool(e['shine']) for e in sheets.values()), 'with shine,', len(own), 'with a picture of their own in the game')


def main(settings, matches, mats, work, out, *more):
    first = next((m[6:] for m in more if m.startswith('first=')), None)
    only, write = tuple(m for m in more if m != 'write' and not m.startswith('first=')), 'write' in more
    files = pickle.load(open(matches, 'rb'))
    a = json.load(open(settings))
    names = [f for f in sorted(files['files']) if (not only or f.startswith(only)) and os.path.exists(f'{a["pieces"]}/{f}')]
    total, sizes, failed = collections.Counter(), [], []
    with ProcessPoolExecutor(a.get('jobs', 5), initializer=start, initargs=(settings, matches, mats, work, out, write, first)) as ex:
        for f, tally, rows, size in ex.map(one, names, chunksize=4):
            if rows is False:
                failed.append(next(iter(tally))[1])
                continue
            files['files'][f] = rows
            if size:
                total.update(tally)
                sizes.append((size[1], size[0], f))
    for k, v in sorted(total.items(), key=str):
        if not (isinstance(k, tuple) and k[0] == 'sign at'):
            print(f'{v:12.0f} {k if isinstance(k, str) else " by ".join(k)}')
    print('signs', [(SEEN.get(k[1], {}).get('name', k[1]), round(v)) for k, v in total.most_common() if isinstance(k, tuple) and k[0] == 'sign at'][:40])
    print(len(names), 'files looked at,', len(sizes), 'changed;', sum(s[1] for s in sizes) >> 20, 'MB before,', sum(s[0] for s in sizes) >> 20, 'after; largest', [(f, b >> 10, a_ >> 10) for a_, b, f in sorted(sizes)[-3:]], 'written' if write else 'nothing written')
    if write:
        pickle.dump(files, open(out.rstrip('/') + '-matches.pkl', 'wb'))
        signs = {' '.join((k[1], SEEN.get(k[1], {}).get('name', ''))): round(v, 1) for k, v in total.most_common() if isinstance(k, tuple) and k[0] == 'sign at'}
        json.dump(signs, open(out.rstrip('/') + '-signs.json', 'w'), indent=0)
    if failed:
        sys.exit('NOT done: ' + '; '.join(failed))


if __name__ == '__main__':
    (look if sys.argv[1] == 'look' else main)(*sys.argv[2 if sys.argv[1] == 'look' else 1:])

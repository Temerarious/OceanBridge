"""Makes the land give way to GTA V's own ground: wherever a real road, walkway, stair, floor or basement exists, the land goes under it.

usage: ls_yield.py <land.npz> <folder with tris_*.npz> <out land.npz> x0 y0 x1 y1 (world; only this box is changed) <cells folder of ls_buildings.py>
A real surface counts only where it is both solid (GTA V's collision) and drawn (the cells): else one would fall through, or walk on nothing. Four cases for a metre of land:
 1. a real surface lies at the land (within 1 m): the land goes below the lowest walkable face there, basements included
 2. a real floor lies below with nothing between it and the sky: the land was a lid on an opening, so it goes below that floor
 3. a real floor lies below, under a ceiling, and nothing real at land level: the land stays, it is the only ground there
 4. nothing real: the land stays"""
import glob
import sys

import numpy as np

OFFSET = np.array([10520.0, -1320.0, 0.0])


def samples(t, step=.4):
    """points on the triangles, about one every `step` metres"""
    a = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) / 2
    long = np.max([np.linalg.norm(t[:, i] - t[:, (i + 1) % 3], axis=1) for i in range(3)], 0)
    n = np.maximum(np.ceil(a / step ** 2 * 1.5), np.ceil(long / step)).astype(int).clip(3, 60000)
    r = np.random.default_rng(5)
    i = np.repeat(np.arange(len(t)), n)
    u, v = r.random((2, len(i)))
    f = u + v > 1
    u[f], v[f] = 1 - u[f], 1 - v[f]
    return t[i, 0] + (t[i, 1] - t[i, 0]) * u[:, None] + (t[i, 2] - t[i, 0]) * v[:, None], i


def load(folder, box, edge=8):
    out = []
    for f in glob.glob(folder + '/tris_*.npz'):
        q = np.load(f)
        t, m = q['t'], q['m']
        lo, hi = t.min(1) + OFFSET, t.max(1) + OFFSET
        ok = (m != 125) & (hi[:, 0] > box[0] - edge) & (lo[:, 0] < box[2] + edge) & (hi[:, 1] > box[1] - edge) & (lo[:, 1] < box[3] + edge)
        if ok.any():
            out.append(t[ok].astype(float) + OFFSET)
    return np.concatenate(out)


def drawn(folder, X, Y, W, H, g):
    """where a drawn level face lies at the land, and where one lies lower"""
    out = np.zeros((2, H * W), bool)
    for f in glob.glob(folder + '/*.npz'):
        t = np.load(f)['p'].astype(float)
        t = t[(t[..., 0].max(1) > X) & (t[..., 0].min(1) < X + W) & (t[..., 1].max(1) > Y) & (t[..., 1].min(1) < Y + H)]
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        t = t[np.abs(n[:, 2]) > .5 * np.linalg.norm(n, axis=1)]
        if not len(t):
            continue
        p, _ = samples(t)
        c = np.rint(p[:, :2] - [X, Y]).astype(int)
        ok = (c >= 0).all(1) & (c[:, 0] < W) & (c[:, 1] < H)
        cell = c[ok, 1] * W + c[ok, 0]
        d = p[ok, 2] - g.ravel()[cell]
        out[0][cell[np.abs(d) < 1.0]] = True
        out[1][cell[d < -1.0]] = True
    return out.reshape(2, H, W)


def spread(a, k, how):
    for ax in (0, 1):
        p = np.pad(a, [(k, k) if i == ax else (0, 0) for i in (0, 1)], 'edge')
        a = how.reduce([np.take(p, range(s, s + a.shape[ax]), ax) for s in range(2 * k + 1)])
    return a


def main():
    q = np.load(sys.argv[1])
    box = [int(float(v)) for v in sys.argv[4:8]]
    z, x0, y0 = q['z'].copy(), int(q['x0']), int(q['y0'])
    e = 8
    X, Y, W, H = box[0] - e, box[1] - e, box[2] - box[0] + 2 * e + 1, box[3] - box[1] + 2 * e + 1
    g = z[Y - y0:Y - y0 + H, X - x0:X - x0 + W].astype(float)
    t = load(sys.argv[2], box)
    f = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    level = np.abs(f[:, 2]) > .5 * np.linalg.norm(f, axis=1)       # one can stand on it (or it is a ceiling)
    p, _ = samples(t[level])
    c = np.rint(p[:, :2] - [X, Y]).astype(int)
    ok = (c >= 0).all(1) & (c[:, 0] < W) & (c[:, 1] < H)
    p, cell = p[ok, 2], c[ok, 1] * W + c[ok, 0]
    d = p - g.ravel()[cell]
    n = W * H

    def low(m):
        a = np.full(n, np.inf)
        np.minimum.at(a, cell[m], p[m])
        return a.reshape(H, W)

    def top(m):
        a = np.full(n, -np.inf)
        np.maximum.at(a, cell[m], p[m])
        return a.reshape(H, W)
    at = np.abs(d) < 1.0
    has = np.isfinite(low(at))
    shown, shown_low = drawn(sys.argv[8], X, Y, W, H, g)
    blank = has & ~shown                                          # solid but not drawn: the land stays visible there
    has &= shown
    deep = low(d < -1.0)
    sky = top(d < -1.0)                                            # the highest real face under the land
    lidded = np.isfinite(deep) & (sky - deep > 1.8)                # another face well above the lowest floor: it has a ceiling
    lid = np.isfinite(deep) & ~has & ~blank & ~lidded
    opening = lid & shown_low
    bed = lid & ~shown_low                                        # an open canal or pit whose floor nothing draws: the land is its floor
    floor = np.where(has | opening, np.minimum(low(at), np.where(np.isfinite(deep), deep, np.inf)), np.inf)
    under = spread(floor, 2, np.minimum) - .25                     # the tiles have a point every 2 m
    solid = ~spread(~(has | opening), 1, np.maximum)               # not where the land is still the only ground beside it
    edge = has & ~solid                                           # beside land that stays: just under the real surface
    new = np.where(solid, np.minimum(g, under), np.where(edge, np.minimum(g, low(at) - .08), g))
    new = np.where(blank, np.minimum(g, low(at) - .02), new)
    new = np.where(bed, deep - .02, new)
    only = np.isfinite(deep) & ~has & lidded
    inner = np.s_[e:-e, e:-e]
    m2 = lambda a: int(a[inner].sum())
    print('land m2', (H - 2 * e) * (W - 2 * e), 'with a real surface', m2(has), 'solid but not drawn', m2(blank), 'openings it covered', m2(opening), 'undrawn beds it covered', m2(bed), 'kept over closed rooms', m2(only), 'lowered', m2(new < g - .01), 'by more than 1 m', m2(new < g - 1))
    keep = z.copy()
    z[box[1] - y0:box[3] - y0 + 1, box[0] - x0:box[2] - x0 + 1] = new[e:-e, e:-e]

    def poke(h):                                                   # the 2 m tiles against the real surface points
        k = h[Y - y0:Y - y0 + H, X - x0:X - x0 + W].astype(float)
        k2 = k[::2, ::2]
        r, s = c[ok][:, 1] / 2, c[ok][:, 0] / 2
        i, j = r.astype(int).clip(0, k2.shape[0] - 2), s.astype(int).clip(0, k2.shape[1] - 2)
        u, v = r - i, s - j
        h_ = k2[i, j] * (1 - u) * (1 - v) + k2[i + 1, j] * u * (1 - v) + k2[i, j + 1] * (1 - u) * v + k2[i + 1, j + 1] * u * v
        s_ = at & shown.ravel()[cell]
        o = s_ & (h_ > p + .03)
        return np.unique(cell[o]).size / max(1, np.unique(cell[s_]).size)
    print(f'real surface with land showing through: before {poke(keep):.1%}, after {poke(z):.1%}')
    walk = has | blank                                            # walkable ground of the new land against the solid one
    print('land now above solid ground', m2((new > np.where(np.isfinite(low(at)), low(at), np.inf) + .05)), 'm2; land edge at the box: unchanged', bool(np.array_equal(keep[box[1]-y0-1], z[box[1]-y0-1])))
    np.savez_compressed(sys.argv[3], z=z.astype('float32'), kind=q['kind'], x0=q['x0'], y0=q['y0'])


if __name__ == '__main__':
    main()

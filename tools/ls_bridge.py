"""The road bridge between Leonida (Draper Island freeway) and Los Santos: an own design, built as solid pieces.

usage: ls_bridge.py plan|build <scratch folder>      plan: route, heights and clearances only
Two ribbons (out: to Los Santos, back: to Leonida) run side by side over the sea and part near Draper into an exit and a flyover."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OFF = np.array([-10850.0, 9090.0, 0.0])              # GTA V -> world
W = 8.6                                             # one ribbon: two lanes and shoulders
MED = .35                                           # half the median
STEP = 4.0

# the freeway's railing, inner foot: x, y, road height (measured on the stock deck)
NORTH = np.array([(-6545, 5355.47, 19.40), (-6570, 5352.67, 19.10), (-6590, 5350.50, 18.82), (-6610, 5348.57, 18.53), (-6630, 5347.00, 18.18), (-6650, 5345.63, 17.83),
                  (-6670, 5344.28, 17.55), (-6690, 5343.08, 17.24), (-6705, 5342.21, 17.08), (-6720, 5341.35, 16.98), (-6735, 5340.48, 16.98)])
SOUTH = np.array([(-6545, 5330.34, 19.38), (-6570, 5327.52, 19.07), (-6590, 5325.27, 18.77), (-6610, 5323.03, 18.44), (-6630, 5320.79, 18.09), (-6650, 5318.50, 17.79),
                  (-6670, 5315.84, 17.51), (-6690, 5312.74, 17.17), (-6705, 5309.94, 16.87), (-6720, 5306.62, 16.55), (-6735, 5302.71, 16.15)])
NORTH = NORTH - [0, .27, -.045]                      # its plinth reaches this much further in; our road lies a finger above theirs
SOUTH = SOUTH + [0, .27, .045]
OPEN = (-6601.5, -6700.85), (-6603.0, -6678.65)      # where the railing goes: north, south (just past the sign bridge)


def dense(p, step=1.0):
    p = np.asarray(p, float)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1))]
    s = np.r_[np.arange(0, d[-1], step), d[-1]]
    return np.stack([np.interp(s, d, p[:, i]) for i in range(p.shape[1])], 1)


def rounded(points):
    """[(x, y, radius)] -> a line with arcs at its corners"""
    out = [np.array(points[0][:2], float)]
    for (a, b, c) in zip(points, points[1:], points[2:]):
        A, B, C, r = *(np.array(q[:2], float) for q in (a, b, c)), b[2]
        u, v = (A - B) / np.linalg.norm(A - B), (C - B) / np.linalg.norm(C - B)
        half = np.arccos(np.clip(u @ v, -1, 1)) / 2
        t = r / np.tan(half)
        m = B + (u + v) / np.linalg.norm(u + v) * r / np.sin(half)
        p, q = B + u * t - m, B + v * t - m
        a0, da = np.arctan2(p[1], p[0]), np.angle(np.exp(1j * (np.arctan2(q[1], q[0]) - np.arctan2(p[1], p[0]))))
        for k in np.linspace(0, 1, max(2, int(abs(da) * r / 2))):
            out.append(m + r * np.array([np.cos(a0 + da * k), np.sin(a0 + da * k)]))
    out.append(np.array(points[-1][:2], float))
    return dense(np.array(out))


def smooth(v, sigma, keep=60):
    """gaussian along the first axis, fading to nothing at both ends so that these stay where they are"""
    r = int(3 * sigma)
    k = np.exp(-.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    v = np.asarray(v, float)
    x = v.reshape(len(v), -1)
    pad = np.concatenate([2 * x[:1] - x[r:0:-1], x, 2 * x[-1:] - x[-2:-r - 2:-1]])
    y = np.stack([np.convolve(pad[:, i], k, 'valid') for i in range(x.shape[1])], 1)
    f = np.clip(np.minimum(np.arange(len(x)), np.arange(len(x))[::-1]) / keep, 0, 1)[:, None]
    f = f * f * (3 - 2 * f)
    return (x + (y - x) * f).reshape(v.shape)


def along(p):
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1))]


def side(p):
    """unit vectors to the right of travel"""
    t = np.gradient(p[:, :2], axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    return np.stack([t[:, 1], -t[:, 0]], 1)


# ---- route ----------------------------------------------------------------------------------------

FORK = np.array([-6700.0, 5342.50])
BEND = np.array([-6830.0, 5335.2])
STRAIT = np.array([-7410.0, 5795.0])
END = np.array([-9671.6, 6518.9])
HEAD = np.array([-.25, .968]) / np.hypot(.25, .968)
MAIN = [(*STRAIT, 700), (-8750, 6085, 1500), (*(END - HEAD * 150), 185), (*END, 0)]


CORNER, JOIN = (-6800, 5270.0, 90), (-6708, 5306.0, 160)


def route():
    u = (STRAIT - BEND) / np.linalg.norm(STRAIT - BEND)
    start = BEND + u * 215                          # here both ribbons are side by side
    mid = smooth(rounded([(*start, 0)] + MAIN), 14)
    s = along(mid)
    knots = np.array([(0, 31.2), (300, 40.5), (650, 49.0), (1000, 54.0), (1150, 54.6), (1300, 54.0), (1700, 49.0), (2200, 42.0), (s[-1] - 160, 36.0), (s[-1] - 60, 33.9), (s[-1], 33.4)])
    from numpy import interp
    z = interp(s, knots[:, 0], knots[:, 1])
    z = smooth(z, 45, 120)
    mid = np.c_[mid, z]
    # the exit: along the freeway's edge, then away to the right
    edge = dense(NORTH[(NORTH[:, 0] >= -6700)][::1])[:, :3]
    edge = edge[edge[:, 0] <= OPEN[0][0]]
    n = side(mid)
    p0, back = mid[0, :2] + n[0] * MED, u
    d = np.array([-1.0, -.058]) / np.hypot(1, .058)  # the freeway's own direction at the fork
    e = edge[-1, :2]
    k = np.linalg.solve(np.stack([d, back], 1), p0 - e)
    away = smooth(rounded([(*e, 0), (*(e + d * k[0]), 330), (*p0, 0)]), 10, 40)
    sa = along(away)
    # a power line crosses the exit from 55 to 90 m behind the fork, its lowest cable at about 19.5: the ramp dips under it, then climbs to the bridge
    za = np.interp(sa, [0, 8, 50, 92, sa[-1]], [edge[-1, 2], edge[-1, 2] - .1, 14.0, 14.2, mid[0, 2]])
    za = smooth(za, 13, 40)
    out = np.concatenate([edge, np.c_[away, za][1:], np.c_[mid[1:, :2] + n[1:] * MED, mid[1:, 2]]])
    fork_out, join_out = len(edge) - 1, len(edge) + len(away) - 2
    # the way back: over the freeway, round to the left and in from the south
    e2 = dense(SOUTH)[::-1]
    e2 = e2[(e2[:, 0] <= OPEN[1][0]) & (e2[:, 0] >= OPEN[1][1] + 1)]
    q0 = mid[0, :2] - n[0] * MED
    r = [(*q0, 0), (-6962, 5438, 260), CORNER, JOIN, (*e2[0, :2], 0)]
    turn = smooth(rounded(r), 7, 30)
    st = along(turn)
    near = lambda x, y: st[np.argmin(np.hypot(turn[:, 0] - x, turn[:, 1] - y))]
    zt = np.interp(st, [0, near(-6866, 5334), near(-6700, 5308.5), st[-1]], [mid[0, 2], 29.0, 18.2, e2[0, 2]])
    zt = smooth(zt, 12, 40)
    m2 = mid[::-1]
    back_ = np.concatenate([np.c_[m2[:, :2] - n[::-1] * MED, m2[:, 2]], np.c_[turn, zt][1:], e2[1:]])
    return dict(mid=mid, out=out, back=back_, fork_out=fork_out, join_out=join_out, join_back=len(m2) - 1, meet_back=len(m2) + len(turn) - 2)


ASIDE, KEEP = 1.6, (112.0, 160.0, 212.0, 256.0)   # a power pole of the game stands at the exit's left edge (186 m in): from here to here the lanes keep that much further right, behind the railing


def aside(s, lead=0.0):
    a, b, c, d = KEEP
    f = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
    s = np.asarray(s, float)
    return ASIDE * f((s - a + lead) / (b - a)) * f((d + lead - s) / (d - c))


def widths(R):
    s = along(R['out'])
    end = s[-1]
    f = lambda s, a, b: np.interp(s, [0, a], [.45, b])
    wo = np.interp(s, [0, 4, 96, end - 60, end - 20, end], [.45, .45, W, W, 7.75, 7.75]) + aside(s, 10.0)
    t = along(R['back'])
    m = t[R['meet_back']]
    wb = np.interp(t, [0, 20, 60, m - 4, m, t[-1] - 4, t[-1]], [7.75, 7.75, W, W, W, .45, .45])
    return wo, wb


def grade(p):
    s = along(p)
    return np.gradient(p[:, 2], s)


def radius(p, k=8):
    t = np.unwrap(np.arctan2(*np.gradient(p[:, :2], axis=0).T[::-1]))
    s = along(p)
    return 1 / np.maximum(np.abs(t[2 * k:] - t[:-2 * k]) / (s[2 * k:] - s[:-2 * k]), 1e-6), t


def ground(SP):
    """height of whatever stands there now: the Draper survey, the Los Santos land and GTA V's hills to come"""
    a = np.array([[float(v) for v in l.split()[:3]] for l in open(SP + '/mv2/grid.txt') if l[0] == '-'])
    D = {}
    for x, y, z in a:
        k = (int(x // 4), int(y // 2))
        D.setdefault(k, []).append(z)
    q = np.load(SP + '/land_city.npz')
    z, x0, y0 = q['z'], int(q['x0']), int(q['y0'])
    h = np.load(SP + '/g5hm.npz')
    H, mn, mx = h['z'], h['mn'], h['mx']

    def at(x, y):
        out = list(D.get((int(x // 4), int(y // 2)), []))
        i, j = int(round(y - 10410 - y0)), int(round(x + 21370 - x0))
        if 0 <= i < z.shape[0] and 0 <= j < z.shape[1] and np.isfinite(z[i, j]) and z[i, j] > -90:
            out.append(float(z[i, j]))
        gx, gy = x - OFF[0], y - OFF[1]
        return out, (gx, gy)
    return at


def plan(SP):
    R = route()
    wo, wb = widths(R)
    at = ground(SP)
    for name, p, w in (('out', R['out'], wo), ('back', R['back'], wb), ('mid', R['mid'], None)):
        s, g = along(p), grade(p)
        r, t = radius(p)
        i = r.argmin() + 8
        print(name, 'length %.0f' % s[-1], 'grade %.3f..%.3f' % (g.min(), g.max()), 'at', p[g.argmin()].round(0), p[g.argmax()].round(0), 'smallest radius %.0f at' % r.min(), p[i].round(0), 'top %.1f' % p[:, 2].max())
        if w is None:
            continue
        n = side(p)
        low = []
        for i in range(0, len(p), 3):
            for u in np.linspace(.8, max(w[i] - .3, .8), 4):
                x, y = p[i, :2] + n[i] * u
                for h in at(x, y)[0]:
                    c = p[i, 2] - h
                    if -6 < c < 7.4 and s[i] > 150 and s[-1] - s[i] > 160:
                        low.append((round(c, 1), round(x), round(y), round(p[i, 2], 1), round(h, 1), round(s[i])))
        print('  low clearance', len(low), sorted(low)[:14])
    mid = R['mid']
    s = along(mid)
    print('  towards the end', [(int(s[-1] - s[i]), *mid[i].round(1).tolist(), [round(h, 1) for h in at(*mid[i, :2])[0]]) for i in range(len(mid) - 1, len(mid) - 330, -30)])
    from PIL import Image, ImageDraw
    k = 3
    x0, y0, x1, y1 = -7060, 5180, -6360, 5500
    I = Image.open(SP + '/zm/hm.png').convert('RGB')
    d = ImageDraw.Draw(I)
    for p, w, c in ((R['out'], wo, (0, 255, 255)), (R['back'], wb, (255, 120, 255))):
        q = p[:, :2] + side(p) * w[:, None]
        for l in (p, q):
            d.line([((x - x0) * k, (y1 - y) * k) for x, y in l[:, :2]], fill=c, width=2)
    I.save(SP + '/zm/plan.png')


# ---- shapes ---------------------------------------------------------------------------------------

TEST = 'slabs' in sys.argv     # eight slabs of the way out in other materials, to compare in the game
DECK, ROAD, STONE, STEEL, PAINT, YELLOW, CABLE, WORN, WORN2, JOINT = range(10)


class Mesh:
    """triangles with a material; `solid` ones also stop cars and feet"""

    def __init__(self):
        self.p, self.k, self.t = [], [], []

    def quads(self, a, b, c, d, k, solid=False):
        """corner lists n x 3 (or single corners), seen from the side where a, b, c, d run anticlockwise"""
        a, b, c, d = np.broadcast_arrays(*(np.atleast_2d(np.asarray(v, float)) for v in (a, b, c, d)))
        t = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
        self.p.append(t)
        self.k.append(np.full(len(t), k))
        if solid:
            self.t.append(t)

    def box(self, m, u, v, w, k, solid=False, top=None):
        """a block round `m` with half axes u, v, w; `top` narrows the end at +w: (share of u, share of v, shift)"""
        m, u, v, w = (np.asarray(x, float) for x in (m, u, v, w))
        a, b, sh = top or (1, 1, 0)
        lo = [m - w + i * u + j * v for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        hi = [m + w + sh + i * u * a + j * v * b for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        if np.dot(np.cross(u, v), w) < 0:
            lo, hi = lo[::-1], hi[::-1]
        for i in range(4):
            j = (i + 1) % 4
            self.quads(lo[i], lo[j], hi[j], hi[i], k, solid)
        self.quads(*hi, k, solid)
        self.quads(*lo[::-1], k, solid)

    def rod(self, a, b, r, k, parts=8):
        a, b = np.asarray(a, float), np.asarray(b, float)
        t = (b - a) / np.linalg.norm(b - a)
        u = np.cross(t, [0, 0, 1.0])
        u /= np.linalg.norm(u)
        v = np.cross(t, u)
        ring = [r * (np.cos(x) * u + np.sin(x) * v) for x in np.arange(5) * 2 * np.pi / 5]
        q = a + (b - a) * np.linspace(0, 1, parts + 1)[:, None]
        for i in range(5):
            j = (i + 1) % 5
            self.quads(q[:-1] + ring[i], q[:-1] + ring[j], q[1:] + ring[j], q[1:] + ring[i], k)

    def all(self):
        return np.concatenate(self.p), np.concatenate(self.k), np.concatenate(self.t)


class Ribbon:
    def __init__(self, p, w):
        self.p, self.w, self.s = p, w, along(p)
        self.n = side(p)

    def at(self, s, u, z=0.0):
        """points at the lengths s, u metres right of the left edge, z above the road"""
        s, u, z = np.broadcast_arrays(np.asarray(s, float), np.asarray(u, float), np.asarray(z, float))
        n = np.stack([np.interp(s, self.s, self.n[:, i]) for i in (0, 1)], -1)
        n /= np.linalg.norm(n, axis=-1, keepdims=True)
        q = np.stack([np.interp(s, self.s, self.p[:, i]) for i in range(3)], -1)
        q[..., :2] += n * u[..., None]
        q[..., 2] += z
        if self.fit is not None:
            q[..., 2] += self.fit(s, q)
        return q

    fit = None
    test = False
    off = staticmethod(lambda s: np.zeros(np.shape(s)))    # how far the lanes keep from the left edge

    def wide(self, s):
        return np.interp(s, self.s, self.w)


def sweep(M, R, S, line, k, solid=False):
    """the outline [(u(s), z)] drawn along the stations S; the outline runs clockwise seen along the road"""
    q = [R.at(S, u(S) if callable(u) else u, z) for u, z in line]
    for i, (a, b) in enumerate(zip(q, q[1:])):
        if np.abs(a - b).max() < 1e-4:
            continue
        kk = k[i] if isinstance(k, (list, tuple)) else k
        M.quads(a[:-1], b[:-1], b[1:], a[1:], kk, solid)


def cap(M, R, s, line, k, solid=False, back=False):
    """closes the end of a swept outline (convex enough for a fan)"""
    q = np.array([R.at(s, u(s) if callable(u) else u, z) for u, z in line])
    for i in range(1, len(q) - 1):
        a, b, c = q[0], q[i], q[i + 1]
        if not back:
            b, c = c, b
        t = np.stack([a, b, c])[None]
        M.p.append(t)
        M.k.append(np.array([k]))
        if solid:
            M.t.append(t)


def parapet(M, R, s0, s1, u, inward):
    """our railing: a low kerb wall, sturdy posts and a broad top beam, about the height of the freeway's own. `u`: its outer face; inward: +1/-1"""
    if s1 - s0 < 3:
        return
    S = np.linspace(s0, s1, max(2, int((s1 - s0) / STEP) + 1))
    f = u if callable(u) else (lambda s: np.full(np.shape(s), float(u)))
    o, i_ = (lambda s: f(s)), (lambda s: f(s) + inward * .38)
    a, b = (o, i_) if inward > 0 else (i_, o)
    m = lambda x: (lambda s: a(s) + x)
    for lo, hi, x0, x1 in ((-.02, .34, 0, .38), (.80, 1.0, .02, .36)):
        line = [(m(x0), lo), (m(x0), hi), (m(x1), hi), (m(x1), lo), (m(x0), lo)]
        sweep(M, R, S, line, STONE)
        cap(M, R, s0, line[:-1], STONE, back=False)
        cap(M, R, s1, line[:-1], STONE, back=True)
    line = [(m(0), 0), (m(0), 1.0), (m(.38), 1.0), (m(.38), 0)]      # solid as one wall
    N = Mesh()
    sweep(N, R, S, line, STONE, True)
    cap(N, R, s0, line, STONE, True)
    cap(N, R, s1, line, STONE, True, True)
    M.t += N.t
    n = max(1, int(round((s1 - s0) / 2.4)))
    c = np.linspace(s0 + .25, s1 - .25, n + 1)
    p, q = R.at(c, a(c) + .19, .57), R.at(c + .05, a(c) + .19, .57)
    for x, y in zip(p, q):
        t = (y - x) / np.linalg.norm(y - x)
        r = np.array([t[1], -t[0], 0])
        M.box(x, t * .16, r * .14, np.array([0, 0, .235]), STONE)


def median(M, R, s0, s1):
    """the wall between both directions, straddling the middle line (R is the middle line)"""
    S = np.linspace(s0, s1, int((s1 - s0) / STEP) + 1)
    line = [(-.35, 0), (-.29, .09), (-.12, .36), (-.09, .92), (.09, .92), (.12, .36), (.29, .09), (.35, 0)]
    sweep(M, R, S, line, STONE, True)
    cap(M, R, s0, line, STONE, True)
    cap(M, R, s1, line, STONE, True, True)


def mouth(M, O, B, road, across, U, Z):
    """where the bridge meets the coast road: paving up to that road's own edge and height, and railings that run on into its kerb and pavement"""
    n = np.cross(road[:, 1] - road[:, 0], road[:, 2] - road[:, 0])
    q = road[np.abs(n[:, 2]) > .8 * np.linalg.norm(n, axis=1)]
    f = np.stack([(q[..., :2] - END) @ across, (q[..., :2] - END) @ HEAD], -1)
    near = (np.abs(f[..., 0]).min(1) < 40) & (np.abs(f[..., 1]).min(1) < 12)
    q, f = q[near], f[near]
    a, b, c = f[:, 0], f[:, 1], f[:, 2]
    d = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])

    def h(u, v):
        with np.errstate(all='ignore'):
            x = ((b[:, 1] - c[:, 1]) * (u - c[:, 0]) + (c[:, 0] - b[:, 0]) * (v - c[:, 1])) / d
            y = ((c[:, 1] - a[:, 1]) * (u - c[:, 0]) + (a[:, 0] - c[:, 0]) * (v - c[:, 1])) / d
        m = (x > -1e-3) & (y > -1e-3) & (x + y < 1.001)
        z = (x * q[:, 0, 2] + y * q[:, 1, 2] + (1 - x - y) * q[:, 2, 2])[m]
        z = z[(z > 30) & (z < 36)]
        return z.max() if len(z) else np.nan
    V = np.arange(6, -4, -.05)

    def runs(u):
        """solid stretches from the road towards us: [(from, to, height at the near end)]"""
        z = np.array([h(u, v) for v in V])
        g = np.isfinite(z)
        out, i = [], 0
        while i < len(V):
            if g[i]:
                j = i
                while j + 1 < len(V) and g[j + 1]:
                    j += 1
                out.append((V[i], V[j], z[j]))
                i = j + 1
            else:
                i += 1
        return out
    P = lambda u, v, z: np.array([*(END + across * u + HEAD * v), z])
    ue = float((O.at(O.s[-1], O.wide(O.s[-1]))[:2] - END) @ across)
    ub = float((B.at(0, B.wide(0))[:2] - END) @ across)
    top, low = [], []
    for u in np.unique(np.r_[np.arange(-17.6, ub, .6), ub, np.linspace(ub, 7.8, 24)]):
        g = runs(u)
        v, z = g[0][1], g[0][2]
        top.append(P(u, v + .03, z))
        if u < ub:                                              # up to the pavement that curls round towards us
            low.append(P(u, g[1][0] - .25, min(z, h(u, g[1][0] - .3) - .06)) if len(g) > 1 else P(u, -2.7, z))
        else:
            if u == ub:
                low.append(P(u, -2.7, z))
                top.append(top[-1])
            low.append(P(u, 0, np.interp(u, U, Z)))
    kerb = [(u, *runs(u)[-1][1:]) for u in np.arange(9.6, 27, 1.2)]
    zt = top[-1][2]
    top.append(P(ue, 2.2, zt))                                  # the last bit runs under the kerb's end
    low.append(P(ue, 0, np.interp(ue, U, Z)))
    top, low = np.array(top), np.array(low)
    M.quads(low[:-1], low[1:], top[1:], top[:-1], ROAD, True)
    e = np.array([0, 0, .5])
    M.quads(top[:-1] - e, top[1:] - e, low[1:] - e, low[:-1] - e, STONE)
    # right: the railing bends round and follows the kerb
    z0 = np.interp(ue, U, Z)
    x = np.linspace(0, 1, 9)[:, None]
    k0 = np.array([kerb[1][0], kerb[1][1] + .04, kerb[1][2]])
    a0, a1 = np.array([ue, -.32, z0]), np.array([ue, k0[1], (z0 + k0[2]) / 2])
    bend = (1 - x) ** 2 * a0 + 2 * x * (1 - x) * a1 + x ** 2 * k0
    line = np.array([P(*p) for p in bend] + [P(u, v + .04, z) for u, v, z in kerb[2:]])
    X = Ribbon(dense(line), np.zeros(1))
    X.w = np.zeros(len(X.p))
    parapet(M, X, 0, X.s[-1], 0.0, -1)
    S = np.linspace(0, X.s[-1], 30)
    sweep(M, X, S, [(-1.1, -.7), (-1.1, -.03), (0, -.03), (0, -.7), (-1.1, -.7)], STONE, True)
    # left: from our railing's end along the back of the pavement to the coast road's wall
    back = [P(ub, -2.72, np.interp(ub, U, Z))]
    for u in np.arange(ub - .3, -14.6, -.8):
        g = runs(u)
        if len(g) > 1 or g[-1][1] < -1:
            back.append(P(u, g[-1][1] + .04, g[-1][2]))
    print('mouth: edge from', np.round([(top[0][:2] - END) @ across, ue], 1), 'kerb', len(kerb), 'pavement', len(back), 'steps to the road', np.round([low[:, 2].min(), low[:, 2].max(), top[:, 2].min(), top[:, 2].max()], 2))
    if len(back) > 2:
        X = Ribbon(dense(np.array(back)), np.zeros(1))
        X.w = np.zeros(len(X.p))
        parapet(M, X, 0, X.s[-1], 0.0, 1)


def ribbon(M, R, s0, s1, left_line, lanes_from, change, dash_from=0.0):
    """the road surface with its lines, the slab and its edges"""
    S = np.unique(np.r_[np.arange(np.ceil(s0 / 3) * 3, s1, 3.0), np.arange(np.ceil(s0 / 24) * 24, s1 - 1, 24.0) + .07, s0, s1])
    S = S[np.r_[True, np.diff(S) > .05]]
    w = R.wide(S)
    u = [(0, 0), (.50, 1), (.68, 0), (1.35, 2), (1.95, 0), (2.95, 2), (3.55, 0), (4.27, 3), (4.41, 0), (5.10, 2), (5.70, 0), (6.70, 2), (7.30, 0)]    # from, what: 1 edge line, 2 wheel track, 3 lane line
    L = [np.minimum(m + (R.off(S) if i else 0), np.maximum(w - .72, 0)) for i, (m, _) in enumerate(u)] + [np.maximum(w - .72, 0), np.maximum(w - .54, 0), w]
    what = [c for _, c in u] + [4, 0]
    mid = (S[:-1] + S[1:]) / 2
    dark = mid >= change
    slab = np.diff(S) < .2                                      # the joints between the slabs
    q = [R.at(S, x, 0) for x in L]
    for i, c in enumerate(what):
        a, b = q[i], q[i + 1]
        k = np.where(dark, ROAD, DECK)
        if c == 1:
            k = np.where(left_line(mid), PAINT, k)
        elif c == 2:
            k = np.where(dark, WORN2, WORN)
        elif c == 3:
            k = np.where((mid > lanes_from[0]) & (mid < lanes_from[1]) & (np.floor(mid / 3).astype(int) % 4 == 0), PAINT, k)
        elif c == 4:
            k = np.full(len(k), PAINT)
        if TEST and R.test:
            k = np.where((mid > 104) & (mid < 296) & ~slab & (k != PAINT), 10 + np.clip((mid - 104) // 24, 0, 7).astype(int), k)
        k = np.where(slab & (k != PAINT), JOINT, k)
        ok = (np.linalg.norm(a[:-1] - b[:-1], axis=1) > .01) | (np.linalg.norm(a[1:] - b[1:], axis=1) > .01)
        for c in np.unique(k[ok]):
            m = ok & (k == c)
            M.quads(a[:-1][m], b[:-1][m], b[1:][m], a[1:][m], c)
    T = np.linspace(s0, s1, max(2, int((s1 - s0) / STEP) + 1))
    W_ = lambda s: R.wide(s)
    sweep(M, R, T, [(W_, 0), (W_, -.42), (lambda s: np.maximum(R.wide(s) - .9, 0) * 1.0, -.55), (0.0, -.55), (0.0, 0)], STONE)
    N = Mesh()
    sweep(N, R, T, [(0.0, 0), (W_, 0), (W_, -.5), (0.0, -.5), (0.0, 0)], STONE, True)
    M.t += N.t


def lamps(M, R, s0, s1, gap=54.0):
    """plain lamp posts on the outer railing, their arm over the road (they give no light yet)"""
    for s in np.arange(s0, s1, gap):
        w = R.wide(s)
        a, b = R.at(s, w + .12, 0), R.at(s, w - 1, 0)
        n = (b - a) / np.linalg.norm(b - a)
        n[2] = 0
        f = np.array([-n[1], n[0], 0])
        z = np.array([0, 0, 1.0])
        M.box(a + z * .55, n * .2, f * .2, z * .6, STONE)
        M.box(a + z * 5.4, n * .1, f * .1, z * 4.6, CABLE, True, top=(.6, .6, 0))
        M.box(a + z * 10.05 + n * 1.2, f * .05, z * .05, n * 1.3, CABLE)
        M.box(a + z * 10.0 + n * 2.6, f * .16, z * .07, n * .45, CABLE)


def girders(M, R, s0, s1, deep=1.25):
    S = np.linspace(s0, s1, max(2, int((s1 - s0) / STEP) + 1))
    for x in (.24, .76):
        c = lambda s, x=x: R.wide(s) * x
        line = [(lambda s: c(s) - .55, -.5), (lambda s: c(s) + .55, -.5), (lambda s: c(s) + .38, -.5 - deep), (lambda s: c(s) - .38, -.5 - deep), (lambda s: c(s) - .55, -.5)]
        sweep(M, R, S, line, STEEL)
        cap(M, R, s0, line[:-1], STEEL)
        cap(M, R, s1, line[:-1], STEEL, back=True)
    for s in np.arange(s0 + 6, s1 - 3, 12.0):               # cross beams
        a, b = R.at(s, R.wide(s) * .24, -.95), R.at(s, R.wide(s) * .76, -.95)
        t = (b - a) / 2
        n = np.array([t[1], -t[0], 0]) / np.linalg.norm(t[:2])
        M.box((a + b) / 2, t, n * .12, np.array([0, 0, .3]), STEEL)


def pier(M, mid, across, half, top, foot, two=False):
    """a cap that narrows downwards on one or two shafts"""
    a = np.array([*across, 0.0])
    f = np.array([-a[1], a[0], 0.0])
    h = 1.5
    M.box(np.array([*mid, top - h / 2]), a * half * .55, f * .95, np.array([0, 0, h / 2]), STONE, True, top=(1 / .55, 1.05, 0))
    for x in ((-.42, .42) if two else (0,)):
        c = np.array(mid) + np.array(across) * half * x
        z1 = top - h
        M.box(np.array([*c, (z1 + foot) / 2]), a * (1.05 if two else 1.35), f * .85, np.array([0, 0, (z1 - foot) / 2]), STONE, True)
        if foot < -4:                                           # a footing at the water line
            M.box(np.array([*c, .2]), a * 2.6, f * 2.4, np.array([0, 0, 1.3]), STONE, True)


def tower(M, R, s, foot):
    """two slender legs that lean in above the road and carry a lens-like opening between two beams"""
    c, d = R.at(s, 0, 0), R.at(s + 1, 0, 0)
    f = d - c
    f = np.array([f[0], f[1], 0]) / np.hypot(f[0], f[1])
    a = np.array([f[1], -f[0], 0])
    z = c[2]
    line = [(foot, 12.4, 2.3, 3.4), (z - 7, 11.6, 1.7, 2.6), (z + 14, 10.9, 1.45, 2.3), (z + 46, 5.6, 1.25, 2.1), (z + 74, 3.4, 1.05, 1.8)]   # height, offset, half widths
    for e in (-1, 1):
        for (z0, x0, u0, v0), (z1, x1, u1, v1) in zip(line, line[1:]):
            lo = np.array([c[0], c[1], z0]) + a * e * x0
            hi = np.array([c[0], c[1], z1]) + a * e * x1
            A = [lo + a * i * u0 + f * j * v0 for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            B = [hi + a * i * u1 + f * j * v1 for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            if np.dot(np.cross(a, f), [0, 0, 1]) < 0:
                A, B = A[::-1], B[::-1]
            for i in range(4):
                j = (i + 1) % 4
                M.quads(A[i], A[j], B[j], B[i], STONE, z0 < z + 20)
            if z1 > z + 70:
                M.quads(*B, STONE)
        M.box(np.array([c[0], c[1], .4]) + a * e * 12.4, a * 5.2, f * 6.0, np.array([0, 0, 1.7]), STONE, True)
    M.box(np.array([c[0], c[1], z - 3.1]), a * 11.2, f * 1.5, np.array([0, 0, 1.2]), STONE, True)
    M.box(np.array([c[0], c[1], z + 45]), a * 5.0, f * 1.3, np.array([0, 0, 1.1]), STONE)
    M.box(np.array([c[0], c[1], z + 72.5]), a * 3.2, f * 1.2, np.array([0, 0, 1.5]), STONE)
    return c, a, z


def stays(M, R, s, reach=176.0, gap=16.0):
    c, d = R.at(s, 0, 0), R.at(s + 1, 0, 0)
    f = np.array([d[0] - c[0], d[1] - c[1], 0])
    a = np.array([f[1], -f[0], 0]) / np.linalg.norm(f)
    n = int(reach / gap)
    for e in (-1, 1):
        for way in (-1, 1):
            for i in range(1, n + 1):
                h = 50 + 22 * i / n
                x = np.interp(h, [46, 74], [5.6, 3.4])
                p = np.array([c[0], c[1], c[2] + h]) + a * e * x
                q = R.at(s + way * i * gap, e * (MED + W + .55), -.15)
                M.rod(p, q, .085, CABLE)
                M.box(q, a * .45, np.cross([0, 0, 1.0], a) * .5, np.array([0, 0, .4]), STONE)


# ---- the whole bridge -----------------------------------------------------------------------------

SPAN = 360.0


def shape(SP):
    r = route()
    wo, wb = widths(r)
    O, B = Ribbon(r['out'], wo), Ribbon(r['back'], wb)
    C = Ribbon(r['mid'], np.zeros(len(r['mid'])))
    at = ground(SP)
    join_o, join_b, meet = O.s[r['join_out']], B.s[r['join_back']], B.s[r['meet_back']]
    fork = O.s[r['fork_out']]
    q = np.load(SP + '/zm/lsend.npy')                           # Los Santos' own road at the junction
    n = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
    road = q[(np.abs(n[:, 2]) > .8 * np.linalg.norm(n, axis=1)) & (q[..., 2].min(1) > 29)]

    def level(xy):
        """height of that road at points, taken a little inside its edge"""
        out = np.empty(len(xy))
        for i, p in enumerate(xy):
            best = None
            for back in (0, .4, .8, 1.2, 2, 3, 4):
                x = p[:2] + HEAD * back
                a, b, c = road[:, 0, :2], road[:, 1, :2], road[:, 2, :2]
                d = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
                with np.errstate(all='ignore'):
                    u = ((b[:, 1] - c[:, 1]) * (x[0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (x[1] - c[:, 1])) / d
                    v = ((c[:, 1] - a[:, 1]) * (x[0] - c[:, 0]) + (a[:, 0] - c[:, 0]) * (x[1] - c[:, 1])) / d
                m = (u > -.001) & (v > -.001) & (u + v < 1.001)
                if m.any():
                    best = (u[m] * road[m, 0, 2] + v[m] * road[m, 1, 2] + (1 - u[m] - v[m]) * road[m, 2, 2]).max()
                    break
            out[i] = np.nan if best is None else best
        return out
    across = np.array([HEAD[1], -HEAD[0]])
    U = np.linspace(-8.4, 8.4, 29)
    E = np.stack([END + across * u for u in U])
    Z = level(E)
    ok = np.isfinite(Z)
    Z = np.interp(U, U[ok], Z[ok])
    print('road at the junction', np.round(Z[::4], 2), 'missing', int((~ok).sum()))
    flat = r['mid'][-1, 2]

    def fit(R, end, sign):
        def f(s, q):
            d = np.abs(s - end)
            k = np.clip(1 - d / 34.0, 0, 1)
            k = k * k * (3 - 2 * k)
            u = (q[..., :2] - END) @ across
            return k * (np.interp(u, U, Z) - flat)
        return f
    O.fit, B.fit, C.fit = fit(O, O.s[-1], 1), fit(B, 0, 1), fit(C, C.s[-1], 1)
    M = Mesh()
    oe, ce = O.s[-1], C.s[-1]
    top = C.s[r['mid'][:, 2].argmax()]
    t0, t1 = 960 - SPAN / 2, 960 + SPAN / 2                     # the two towers, along the middle line
    change = t1 + 200                                           # behind the big span the road wears Los Santos' darker surface
    O.test, O.off = True, aside
    ribbon(M, O, 0, oe, lambda s: s > fork, (96, oe - 30), change + join_o)
    N = Mesh()
    # the way back counts from Los Santos: its dark part comes first
    ribbon(N, B, 0, B.s[-1], lambda s: s < meet, (30, meet), -1)
    p, k, t = N.all()
    k = np.where((k == ROAD) & False, DECK, k)
    lim = C.at(change, 0)
    g = C.at(change + 1, 0) - lim
    dark = ((p.mean(1) - lim) @ g > 0) & (p.mean(1)[:, 0] < -8000)
    k = np.where((k == ROAD) & ~dark, DECK, np.where((k == WORN2) & ~dark, WORN, k))
    M.p.append(p), M.k.append(k), M.t.append(t)
    # railings
    parapet(M, O, .3, oe - .3, lambda s: O.wide(s), -1)
    parapet(M, B, 2.75, B.s[-1] - .3, lambda s: B.wide(s), -1)
    mouth(M, O, B, q, across, U, Z)
    apart = 1.5
    d_o = next(i for i in range(r['join_out'], 0, -1) if np.min(np.hypot(*(O.p[i, :2] - B.p[r['join_back']:r['join_back'] + 400, :2]).T)) > apart)
    d_b = next(i for i in range(r['join_back'], len(B.p)) if np.min(np.hypot(*(B.p[i, :2] - O.p[r['fork_out']:r['join_out'] + 1, :2]).T)) > apart)
    parapet(M, O, fork + 3.0, O.s[d_o], aside, 1)
    parapet(M, B, B.s[d_b], meet - 3.0, 0.0, 1)
    # between the ribbons, where they come together: one closed surface with a wall
    a, b = O.p[d_o:r['join_out'] + 1], B.p[r['join_back']:d_b + 1][::-1]
    x = np.linspace(0, 1, 24)
    f = lambda q: np.stack([np.interp(x, np.linspace(0, 1, len(q)), q[:, i]) for i in range(3)], 1)
    a, b = f(a), f(b)
    M.quads(b[:-1], a[:-1], a[1:], b[1:], STONE, True)
    m = (a + b) / 2
    X = Ribbon(dense(m), np.zeros(1))
    X.w = np.zeros(len(X.p))
    median(M, X, .2, X.s[-1])
    median(M, C, 0, ce - 42)
    S = np.linspace(0, ce, int(ce / STEP))                       # under the wall and beyond it
    sweep(M, C, S, [(-MED, 0), (MED, 0)], STONE, True)
    sweep(M, C, S, [(MED, -.55), (-MED, -.55)], STONE)
    for u in (-.2, .1):                                         # two yellow lines up to the junction
        T = np.linspace(ce - 40, ce - 7, 12)
        sweep(M, C, T, [(u, .012), (u + .1, .012)], YELLOW)
    T = np.array([oe - 4.6, oe - 4.1])                          # where cars stop before the coast road
    sweep(M, O, T, [(.5, .012), (lambda s: O.wide(s) - .6, .012)], PAINT)
    # girders
    girders(M, O, fork + 22, oe - 2)
    girders(M, B, 2, meet - 12, 1.1)
    lamps(M, O, fork + 25, oe - 20)
    lamps(M, B, 45, meet - 30)
    # towers and cables
    for s in (t0, t1):
        tower(M, C, s, -26.0)
        stays(M, C, s)
    S = np.linspace(t0 - 180, t1 + 180, 180)                     # deeper edge beams where the cables hold
    for e in (-1, 1):
        x0 = e * (MED + W)
        l = [(x0, -.1), (x0 + e * 1.0, -.25), (x0 + e * 1.0, -1.3), (x0, -1.75), (x0, -.1)]
        sweep(M, C, S, l if e > 0 else l[::-1], STONE)
    # piers
    spots, busy = [], 0
    def roads(xy, reach=3.2):
        """is there a road or a building under this spot?"""
        h = [z for i in (-reach, 0, reach) for j in (-reach, 0, reach) for z in at(xy[0] + i, xy[1] + j)[0]]
        return max(h, default=-20.0)
    def row(R, s0, s1, gap, half, off, two, deep, limit=11.8):
        nonlocal busy
        s = s0
        while s < s1:
            for d in (0, 4, -4, 8, -8, 12, -12, 16):
                w = R.wide(s + d)
                m = R.at(s + d, w / 2 if off is None else off, 0)
                g = roads(m)
                if g < limit or m[0] < -9400 and g < m[2] - 6:
                    break
            else:
                busy += 1
                s += gap
                continue
            n = np.array([np.interp(s + d, R.s, R.n[:, i]) for i in (0, 1)])
            h = half or max(w / 2 - .5, 1.6)
            land = [z for z in at(m[0], m[1])[0] if z > -90]
            foot = (min(land) - 3) if land and min(land) > -2 else -26.0
            pier(M, m[:2], n / np.linalg.norm(n), h, m[2] - .5 - deep, foot, two)
            spots.append([*m[:2].round(1).tolist(), round(foot, 1), round(float(m[2]), 1)])
            s += gap
    row(O, 62, O.s[d_o] - 10, 36.0, None, None, False, 1.25)
    row(B, B.s[d_b] + 10, B.s[-1] - 62, 34.0, None, None, False, 1.1)
    row(C, 20, t0 - 190, 48.0, MED + W - .8, 0.0, True, 1.25)
    row(C, t0 - 182, t0 - 180, 48.0, MED + W + .6, 0.0, True, 1.4)
    row(C, t1 + 182, ce - 30, 48.0, MED + W - .8, 0.0, True, 1.25)
    # the abutment under the last metres
    e = C.at(ce - 5, 0, 0)
    n = np.array([np.interp(ce - 5, C.s, C.n[:, i]) for i in (0, 1)])
    M.box(np.array([e[0], e[1], e[2] - 8.6]), np.array([*n, 0]) * 8.2, np.array([-n[1], n[0], 0]) * 4.6, np.array([0, 0, 6.9]), STONE, True)
    print('piers', len(spots), 'places left out', busy, 'towers at', C.at(t0, 0).round(0), C.at(t1, 0).round(0), 'highest road', round(float(r['mid'][:, 2].max()), 1))
    return M, dict(out=r['out'], back=r['back'], mid=r['mid'], wo=wo, wb=wb, piers=spots, O=O, B=B, C=C)


def palette(SP):
    from ls_match import linear
    m = json.load(open(SP + '/leonida/materials.json'))
    import struct
    def one(i, want=None, tint=None, metres=None):
        q = m[i]
        c = q.get('consts')
        c = c if isinstance(c, (list, tuple)) else None
        t = tint or ([float(v) for v in np.minimum(linear(want) / linear(q['mean']), 1)] if want else [1.0, 1.0, 1.0])
        return dict(dif=q['dif'], spec=m[85]['spec'], bump=q['bump'], detail=q['detail'], kind='concrete', base=str(i), metres=metres or q['metres'], tint=t, ground=False,
                    numbers=numbers(q), mean=q['mean'])
    def also(q, more):
        q['numbers'].update({str(i): v for i, v in more.items()})
        return q
    def numbers(q):
        c = q['consts']
        if isinstance(c, str):
            b = bytes.fromhex(c)
            return {str(i): struct.unpack_from('<f', b, 4 * i)[0] for i in (3, 46, 47)}
        return {str(i): float(c[i]) for i in (3, 46, 47)}
    # seen in the game (slabs side by side): the tint does nothing on these surfaces, only the picture's own brightness counts. The freeway's concrete lies near 76;
    # 103 and 133 come out white, 60 is a little darker for the wheel tracks
    return [one(76, metres=6.0), one(30), one(103, metres=4.0), one(38), one(148), one(148, tint=[.50, .33, .05]), one(148), one(76, metres=6.0), one(28, metres=4.0), one(38)] + ([one(i) for i in (67, 74, 85, 60, 28, 46, 40, 92)] if TEST else [])


def pieces(M):
    """cuts the bridge into parts no longer than the game's models may be"""
    p, k, t = M.all()
    a = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
    p, k = p[a > 1e-4], k[a > 1e-4]
    a = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
    t = t[a > 1e-4]
    cell = lambda q: np.floor(q.mean(1)[:, 0] / 170).astype(int)
    c, d = cell(p), cell(t)
    return [(int(i), p[c == i], k[c == i], t[d == i]) for i in np.unique(c)]


def build(SP):
    import ls_buildings as LB
    import convert_ls_rage9 as CV
    BR = os.environ['OB_REF']
    sys.path[:0] = [BR + '/ref/VISE/scripts/stream-prop', SP + '/atlas/builder']
    import map_types
    import rhash
    M, info = shape(SP)
    out = SP + '/bridge'
    os.makedirs(out + '/stream', exist_ok=True)
    for f in os.listdir(out + '/stream'):
        os.remove(out + '/stream/' + f)
    json.dump(dict(rooms=[], table=palette(SP), use={}, sheets=[], soft=[], files={}, white=None), open(out + '/match.json', 'w'))
    LB.start_write(dict(match=out + '/match.json', vise_scripts=BR + '/ref/VISE/scripts', stock=SP, work=SP + '/ev6', land=SP + '/land.npz', donor_dir=HERE + '/donors_ls6',
                        out=out, tmp=out, near='lsb', openings=None, atlas=SP + '/atlas/builder', mould=SP + '/atlas/mould_street', landtmp=SP + '/landtmp'))
    made = []
    for i, p, k, t in pieces(M):
        p, q, k = (lambda p, n, k: LB.small(p, n, k))(p, np.zeros((len(p), 3, 5)), k)
        f = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        f /= np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-9)
        n = np.zeros((len(p), 3, 5), '<f4')
        n[..., :3] = f[:, None]
        todo = [(p, n, k, t)]
        j = 0
        while todo:
            p, n, k, t = todo.pop()
            if not len(p):
                if len(t):
                    raise SystemExit('collision without a model')
                continue
            LB.WHY.clear()
            got = LB.piece(f'lsb_{-i:02d}_{j}', p, n, k, t)
            if got is None:
                c = p.mean(1)
                ax = int(np.ptp(p.reshape(-1, 3), axis=0).argmax())
                m = np.median(c[:, ax])
                a, b = c[:, ax] < m, t.mean(1)[:, ax] < m
                todo += [(p[a], n[a], k[a], t[b]), (p[~a], n[~a], k[~a], t[~b])]
                continue
            made += got
            j += 1
    with open(out + '/stream/ls_bridge.ztyp', 'wb') as f:
        f.write(CV.archetypes(map_types, open(BR + '/survey/gtav/vespucci/pilot_vb01/donor/am_electronics.#typ', 'rb').read(), 'prop_am_camera_action_01a', [(m[0], m[2], m[3]) for m in made], 6000.0))
    json.dump(dict(format='gta6-ocean-bridge-addon-v1', props=[
        dict(name=m[0], visual_hash64=f'0x{rhash.mm3_64(m[0]):016X}', collision_hash64='0x0000000000000000', x=m[1][0], y=m[1][1], z=m[1][2], stream=3500.0, solid=int(m[5] > 0),
             rx=0.0, ry=0.0, rz=0.0) for m in made]), open(out + '/05_ls_bridge.json', 'w'), indent=1)
    for m in made:
        print(m[0], m[1], [round(b - a) for a, b in zip(m[2], m[3])], 'triangles', m[4], 'solid', m[5], 'kB', m[6] // 1000)
    np.savez(out + '/route.npz', **{k: info[k] for k in ('out', 'back', 'mid', 'wo', 'wb')}, piers=np.array(info['piers']))
    print(len(made), 'pieces', sum(m[4] for m in made), 'triangles', round(sum(m[6] for m in made) / 1e6, 1), 'MB')


def check(SP):
    """surfaces that face the wrong way, seams in the road, and piers standing on roads"""
    M, I = shape(SP)
    p, k, t = M.all()
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    a = np.linalg.norm(n, axis=1)
    m = np.isin(k, (DECK, ROAD, PAINT, YELLOW, WORN, WORN2, JOINT)) & (a > 1e-3)
    print('road triangles', int(m.sum()), 'facing down', int((n[m, 2] < 0).sum()))
    n2 = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    print('solid', len(t), 'all', len(p))
    for name, R in (('out', I['O']), ('back', I['B'])):         # what a wheel finds along both lanes, falling from a metre up
        for lane in (2.4, 6.2):
            s = np.arange(35, R.s[-1] - 35, 7.0)
            q = R.at(s, lane, 0)
            miss, off, wrong = 0, 0, 0
            up = n2[:, 2] > .7 * np.linalg.norm(n2, axis=1)
            T = t[up]
            lo, hi = T[..., :2].min(1), T[..., :2].max(1)
            for x in q:
                c = T[(lo[:, 0] <= x[0]) & (hi[:, 0] >= x[0]) & (lo[:, 1] <= x[1]) & (hi[:, 1] >= x[1])]
                h = []
                for A, B_, C_ in c:
                    d = (B_[1] - C_[1]) * (A[0] - C_[0]) + (C_[0] - B_[0]) * (A[1] - C_[1])
                    if abs(d) < 1e-9:
                        continue
                    u = ((B_[1] - C_[1]) * (x[0] - C_[0]) + (C_[0] - B_[0]) * (x[1] - C_[1])) / d
                    v = ((C_[1] - A[1]) * (x[0] - C_[0]) + (A[0] - C_[0]) * (x[1] - C_[1])) / d
                    if min(u, v, 1 - u - v) > -1e-6:
                        h.append(u * A[2] + v * B_[2] + (1 - u - v) * C_[2])
                h = [z for z in h if abs(z - x[2]) < 1.6]
                miss += not h
                off += bool(h) and abs(max(h) - x[2]) > .06
            print(name, 'lane', lane, 'points', len(q), 'without road', miss, 'not at road height', off)


if __name__ == '__main__':
    dict(plan=plan, build=build, check=check)[sys.argv[1]](sys.argv[2])

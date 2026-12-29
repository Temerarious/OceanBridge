"""Los Santos ground: GTA V collision layers -> one height and four paints per metre.

The land keeps its own heights and its own sea level (0, the same as Leonida's); the bridge comes down to it, never the other way round.

usage: ls_heights.py <ls_layers.dll> <folder with lay_z.npy, lay_m.npy> <out.npz> [picture.png]"""
import ctypes
import sys
import time

import numpy as np

GX0, GY0 = -2432, -3840                 # GTA V metres of the first cell
OFF = 10520, -1320                      # GTA V -> world
DEEP = -26.0
TAR, SAND = (4, 5, 6, 7, 181), tuple(range(18, 25))
GREEN = (*range(35, 49), 50, 51, 52, 53, 180)
GROUND = (*TAR, *SAND, *GREEN, 1, 2, 3, 9, 10, 11, 12, 15, 16, 17, 31, 32, 33, 34, 68, 173, 174, 175, 179)


def fill(z, ok):
    """holes from their surroundings, coarse to fine"""
    lv = [(np.where(ok, z, 0).astype(np.float32), ok.astype(np.float32))]
    while min(lv[-1][0].shape) > 2:
        a, b = (np.pad(q, [(0, s % 2) for s in q.shape]) for q in lv[-1])
        s = lambda q: q[::2, ::2] + q[1::2, ::2] + q[::2, 1::2] + q[1::2, 1::2]
        n = s(b)
        lv.append((s(a * b) / np.maximum(n, 1e-6), np.minimum(n, 1)))
    f = lv[-1][0]
    for a, b in lv[-2::-1]:
        u = np.repeat(np.repeat(f, 2, 0), 2, 1)[:a.shape[0], :a.shape[1]]
        f = a * b + blur(u, 1) * (1 - b)
    return f


def blur(z, r):
    for ax in (0, 1):
        p = np.pad(z, [(r + 1, r) if k == ax else (0, 0) for k in (0, 1)], 'edge').cumsum(ax, dtype=np.float64)
        n = z.shape[ax]
        z = ((np.take(p, range(2 * r + 1, n + 2 * r + 1), ax) - np.take(p, range(0, n), ax)) / (2 * r + 1)).astype(np.float32)
    return z


def main(dll, folder, out, pic=None):
    t0 = time.time()
    d, V = ctypes.CDLL(dll), ctypes.c_void_p
    d.window.argtypes, d.window.restype = [V] + [ctypes.c_int] * 4, None
    d.nearest.argtypes, d.nearest.restype = [V, ctypes.c_int, ctypes.c_int, V], None

    def win(z, r, hi):
        z = np.array(z, '<f4', order='C')
        d.window(z.ctypes.data, z.shape[1], z.shape[0], r, hi)
        return z

    def near(on):
        o = np.empty((*on.shape, 2), '<i2')
        on = np.ascontiguousarray(on, np.uint8)
        d.nearest(on.ctypes.data, on.shape[1], on.shape[0], o.ctypes.data)
        return o
    Z, M = np.load(folder + '/lay_z.npy'), np.load(folder + '/lay_m.npy')
    h, w, K = Z.shape
    good = np.zeros(256, bool)
    good[list(GROUND)] = True
    z, m = np.full((h, w), np.nan, '<f4'), np.full((h, w), 255, np.uint8)
    for k in range(K - 1, -1, -1):
        q = good[M[..., k]] & (Z[..., k] < 1e8)
        z[q], m[q] = Z[..., k][q], M[..., k][q]
    seen = Z[..., 0] < 1e8
    ok = ~np.isnan(z)
    # shafts far below everything round them, then roofs and decks above it
    f = fill(np.nan_to_num(z), ok)
    x, y = -190 - GX0, -170 - GY0                                # the shaft under downtown's building site
    ok[y:y + 330, x:x + 330] &= f[y:y + 330, x:x + 330] > 38
    for r, up in ((5, 1.6), (12, 2.5), (25, 4), (50, 6.5), (80, 10)):
        f = fill(np.nan_to_num(z), ok)
        ok &= ~(f - win(win(f, r, 0), r, 1) > up)
    print('cleaned', round(time.time() - t0, 1), 's; ground known under', round(float(ok.mean()), 3))
    f = fill(np.nan_to_num(z), ok)
    # past the edge of the city the land falls into the sea
    o = near(seen[::4, ::4])
    far = np.repeat(np.repeat(np.hypot(o[..., 0], o[..., 1]) * 4, 4, 0), 4, 1).astype(np.float32)
    yy, xx = np.indices((h // 4, w // 4))
    at = np.clip(yy + o[..., 1], 0, h // 4 - 1), np.clip(xx + o[..., 0], 0, w // 4 - 1)
    edge = np.repeat(np.repeat(blur(f, 6)[::4, ::4][at], 4, 0), 4, 1)
    far = blur(far, 6)
    outside = far > 6
    slope = blur(edge, 10) - .55 * far
    f = np.where(outside, slope, f)
    f = np.maximum(f, DEEP - 4)
    # paints: grass, asphalt, concrete, the rest is sand
    kind = np.full((h, w), 2, np.uint8)                          # concrete
    for ids, k in ((TAR, 1), (GREEN, 0), (SAND, 3)):
        kind[ok & np.isin(m, ids)] = k
    kind[outside] = 0
    kind[(f < 1.0) & (kind != 1) & outside] = 3
    kind[~seen & (f < 1.5)] = 3
    np.savez(out, z=f.astype('<f4'), kind=kind, x0=GX0 + OFF[0], y0=GY0 + OFF[1])
    print('land above the sea', round(float((f > 0).mean() * w * h / 1e6), 2), 'km2; heights', f.min(), f.max(), round(time.time() - t0, 1), 's')
    if pic:
        from PIL import Image
        c = np.array([(70, 150, 60), (62, 62, 68), (165, 165, 160), (226, 204, 140)], np.float32)[kind]
        gy_, gx_ = np.gradient(f)
        c = c * (1 - np.clip(gx_ * .5 + gy_ * -.5, -.45, .45))[..., None]
        c[f < 0] = np.array([20, 70, 130]) + 60 * np.clip(1 + f[f < 0] / 20, 0, 1)[..., None]
        im = Image.fromarray(np.clip(c, 0, 255).astype(np.uint8)[::-1])
        im.resize((w // 4, h // 4)).save(pic)
        x, y = 8740 - OFF[0] - GX0, h - (-2120 - OFF[1] - GY0)
        im.crop((x, y, x + 620, y + 360)).resize((1240, 720)).save(pic.replace('.png', '_landing.png'))


if __name__ == '__main__':
    main(*sys.argv[1:])

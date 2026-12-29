"""Ground of all of GTA V: collision layers -> one height and one paint per metre. The finished city's ground is taken over as it is.

usage: ls_heights_all.py <ls_layers.dll> <folder with lay_z.npy, lay_m.npy> <city land.npz> <city lay_z.npy> <out.npz> [picture.png]
Natural ground is never taken for a roof, however steep; only built surfaces that stand over the natural ground beside them (bridges, roofs, decks) are left out."""
import ctypes, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ls_heights import fill, blur, GROUND, TAR, DEEP
GX0, GY0, OFF = -4096, -4096, (-10850, 9090)
NAT = (9, 10, 11, 16, 17, *range(18, 25), *range(31, 54))
SANDY = (16, 17, *range(18, 25), *range(31, 38), 43, 44, 45)
GREEN = (38, 39, 40, 41, 42, *range(46, 54), 180)

def main(dll, folder, city, cityz, out, pic=None):
    t0 = time.time(); say = lambda *a: print(round(time.time() - t0), 's', *a, flush=True)
    d, V = ctypes.CDLL(os.path.abspath(dll)), ctypes.c_void_p
    d.window.argtypes, d.window.restype = [V] + [ctypes.c_int] * 4, None
    d.nearest.argtypes, d.nearest.restype = [V, ctypes.c_int, ctypes.c_int, V], None
    def win(z, r, hi):
        z = np.array(z, '<f4', order='C'); d.window(z.ctypes.data, z.shape[1], z.shape[0], r, hi); return z
    def near(on):
        o = np.empty((*on.shape, 2), '<i2'); on = np.ascontiguousarray(on, np.uint8); d.nearest(on.ctypes.data, on.shape[1], on.shape[0], o.ctypes.data); return o
    Z, M = np.load(folder + '/lay_z.npy', mmap_mode='r'), np.load(folder + '/lay_m.npy', mmap_mode='r')
    h, w, K = Z.shape
    good, nat = np.zeros(256, bool), np.zeros(256, bool)
    good[list(set(GROUND) | set(NAT))] = True; nat[list(NAT)] = True; nat[255] = False
    z, m = np.full((h, w), np.nan, '<f4'), np.full((h, w), 255, np.uint8)
    for k in range(K - 1, -1, -1):
        a, b = np.asarray(Z[..., k]), np.asarray(M[..., k]); q = good[b] & (a < 1e8); z[q], m[q] = a[q], b[q]
    seen = np.asarray(Z[..., 0]) < 1e8
    ok, n = ~np.isnan(z), nat[m]
    say('lowest ground')
    fn = fill(np.nan_to_num(z), ok & n)
    up = np.nan_to_num(z) - fn
    gone = ok & ~n & (up > 3.0)
    ok &= ~gone
    f = fill(np.nan_to_num(z), ok); say('built decks left out', round(float(gone.sum()) / 1e6, 2), 'km2')
    # pits of one or two cells: holes between two pieces of collision
    pit = ok & (win(win(f, 2, 1), 2, 0) - f > 6.0) ; ok &= ~pit; f = fill(np.nan_to_num(z), ok); say('narrow pits', int(pit.sum()), 'm2')
    c = 8; o = near(seen[::c, ::c]); hh, ww = o.shape[:2]
    up8 = lambda a: np.repeat(np.repeat(a, c, 0), c, 1)[:h, :w]
    far = blur(up8(np.hypot(o[..., 0], o[..., 1]).astype('<f4') * c), 8)
    yy, xx = np.indices((hh, ww)); at = np.clip(yy + o[..., 1], 0, hh - 1), np.clip(xx + o[..., 0], 0, ww - 1)
    edge = blur(up8(blur(f, 6)[::c, ::c][at]), 10)
    outside = far > 8
    f = np.where(outside, np.minimum(edge, 0) - .55 * far, f); f = np.maximum(f, DEEP - 4).astype('<f4')
    kind = np.full((h, w), 2, np.uint8)
    for ids, k in ((TAR, 1), (GREEN, 0), (SANDY, 3)):
        kind[ok & np.isin(m, ids)] = k
    kind[outside | (~seen & (f < 1.5))] = 3
    # the city as it is, a little inside its own edge
    q = np.load(city); cz, ck = q['z'], q['kind']; cs = np.load(cityz, mmap_mode='r')[..., 0] < 1e8
    whole = win(win(np.pad(cs, 80).astype('<f4'), 70, 1), 76, 0)[80:-80, 80:-80]      # gaps in the city's collision (under its buildings) are city too
    y, x = -3840 - GY0, -2432 - GX0; s = np.s_[y:y + cz.shape[0], x:x + cz.shape[1]]
    keep = (whole > .5) & (cs | ~seen[s])
    rim = keep & ~(win(keep.astype('<f4'), 1, 0) > .5) & seen[s]
    step = np.abs(f[s] - cz)[rim]
    f[s] = np.where(keep, cz, f[s]); kind[s] = np.where(keep, ck, kind[s])
    mask = np.zeros((h, w), bool); mask[s] = keep
    say('city kept', round(float(keep.mean() * keep.size / 1e6), 2), 'km2; step at its edge: usual', round(float(np.median(step)), 2), 'm, 95 % under', round(float(np.quantile(step, .95)), 2))
    np.savez(out, z=f, kind=kind, city=mask, x0=GX0 + OFF[0], y0=GY0 + OFF[1])
    say('land above the sea', round(float((f > 0).sum()) / 1e6, 2), 'km2, heights', float(f.min()), float(f.max()))
    if pic:
        from PIL import Image
        g = f[::4, ::4]; kk = kind[::4, ::4]
        c = np.array([(80, 130, 60), (62, 62, 68), (150, 150, 145), (205, 180, 125)], np.float32)[kk]; gy, gx = np.gradient(g, 4)
        c = c * (1 - np.clip(gx * .8 - gy * .8, -.5, .5))[..., None]; c[g < 0] = np.array([20, 70, 130])
        c[seen[::4, ::4] == 0] *= .6
        Image.fromarray(np.clip(c, 0, 255).astype(np.uint8)[::-1]).resize((w // 8, h // 8)).save(pic)
if __name__ == '__main__': main(*sys.argv[1:])

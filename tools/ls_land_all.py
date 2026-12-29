"""Ground of all of GTA V as tiles: 512 m wide (a point every 4 m) round the finished city, whose own 256 m tiles stay unless their land changed; far tiles for everything.

usage: ls_land_all.py <land_all.npz> <old city land.npz> <old 00_ls_land.json> <folder with atlas/builder and atlas/mould_street> <VISE scripts> <donor typ> <out> <tmp>"""
import json, os, struct, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ls_land as LL
S0 = LL.S0
AX, AY, CELL = -13434, 8362, 256                     # a corner of the city's tiles
DEEPEST = -12.0

def init(a):
    LL.setup(a)

def coarse(z, W):
    """the land as the 4 m tile draws it, so that the solid ground is what one sees"""
    n = z.shape[0]; k = z[::4, ::4]; A, B, D, C = k[:-1, :-1], k[:-1, 1:], k[1:, :-1], k[1:, 1:]
    i = np.arange(n); c = np.minimum(i // 4, k.shape[0] - 2); f = (i - 4 * c) / 4.0
    r, s = np.ix_(c, c); v, u = f[:, None], f[None]
    a, b, d, e = A[r, s], B[r, s], D[r, s], C[r, s]
    ac = np.abs(a - e) <= np.abs(b - d)
    one = np.where(u >= v, a + (b - a) * u + (e - b) * v, a + (e - d) * u + (d - a) * v)
    two = np.where(u + v <= 1, a + (b - a) * u + (d - a) * v, e + (d - e) * (1 - u) + (b - e) * (1 - v))
    return np.ascontiguousarray(np.where(ac, one, two), '<f4')

def solid(z, W, wide, edge, tmp):
    """collision of a tile of any even number of 256 m squares, as one composite"""
    n = wide + 2 * edge + 1; h = wide / 2; Q = [(x, y) for y in range(0, wide, 256) for x in range(0, wide, 256)]
    for f in os.listdir(tmp):
        if f.startswith('hash_'): os.remove(os.path.join(tmp, f))
    LL.DLL.solids(z.ctypes.data, W.ctypes.data, n, n, -h - edge, -h - edge, '\n'.join('%d %d %016x' % (x - h, y - h, i + 1) for i, (x, y) in enumerate(Q)).encode(), LL.SOLID, tmp, os.path.join(tmp, 'boxes.txt'))
    Bs = [open(f, 'rb').read()[16:] for f in (os.path.join(tmp, 'hash_%016x.zbn' % (i + 1)) for i in range(len(Q))) if os.path.exists(f)]
    if not Bs: raise ValueError('no solid ground')
    out = bytearray(Bs[0]); u64 = lambda b, o: struct.unpack_from('<Q', b, o)[0]; kids, mats, marks = [], b'', b''
    for i, B in enumerate(Bs):
        at = 0
        if i:
            out += bytes(-len(out) % 16); at = len(out); out += B
        m = struct.unpack_from('<H', B, 0x98)[0]; kp = u64(B, 0x70) - S0
        mats += B[u64(B, 0x78) - S0:][:64 * m]; marks += B[u64(B, 0x88) - S0:][:16 * m]
        for j in range(m):
            c = u64(B, kp + 8 * j) - S0; kids.append(S0 + at + c)
            if at:
                for o in (0x88, 0xB0, 0xF0, 0x118, 0x130, 0x138, 0x148):
                    v = u64(B, c + o)
                    if v:
                        struct.pack_into('<Q', out, at + c + o, v + at)
                        if o == 0x130: struct.pack_into('<Q', out, at + v - S0 + 0x50, u64(B, v - S0 + 0x50) + at)
    def add(d):
        out.extend(bytes(-len(out) % 16)); p = len(out); out.extend(d); return S0 + p
    k = add(struct.pack('<%dQ' % len(kids), *kids)); a = add(mats); b = add(marks)
    struct.pack_into('<4Q', out, 0x70, k, a, a, b); struct.pack_into('<HH', out, 0x98, len(kids), len(kids))
    hi = np.max([struct.unpack_from('<3f', B, 0x20) for B in Bs], 0); lo = np.min([struct.unpack_from('<3f', B, 0x30) for B in Bs], 0); mid = (lo + hi) / 2
    for o, v in ((0x20, hi), (0x30, lo), (0x40, mid), (0x50, mid)): struct.pack_into('<3f', out, o, *map(float, v))
    struct.pack_into('<f', out, 0x14, float(np.linalg.norm(hi - mid)) * 1.0001 + .001)
    return out

def tile(j):
    name, x, y, wide, hard, drop = j; edge = 16
    z, W = LL.part(x, y, wide, edge, not hard)
    if hard and wide == 512: z = coarse(z, W)
    n = wide + 2 * edge + 1; zz = np.ascontiguousarray(z - drop, '<f4')
    S, G = LL.MK.body(name, 'slod2', x, y, wide, wide, (zz.ctypes.data, W.ctypes.data, n, n, x - edge, y - edge)); S = bytearray(S); kids = 0
    if hard:
        tmp = os.path.join(LL.A['tmp'], str(os.getpid())); os.makedirs(tmp, exist_ok=True)
        B = bytearray(solid(z, W, wide, edge, tmp)); kids = struct.unpack_from('<H', B, 0x98)[0]; LL.embed(S, B)
        S[struct.unpack_from('<Q', S, 8)[0] - S0 + 8] = 1 if len(S) <= 65536 else 2
    data = LL.MK.file([(name, (S, G))], True)
    open(os.path.join(LL.A['out'], 'stream', name + '.zdr'), 'wb').write(data)
    return name, x + wide / 2, y + wide / 2, struct.unpack_from('<3f', S, 0x30), struct.unpack_from('<3f', S, 0x40), len(data), hard, kids

def main(land, oldland, oldlist, sp, vise, typ, out, tmp):
    t0 = time.time(); say = lambda *a: print(round(time.time() - t0), 's', *a, flush=True)
    os.makedirs(out + '/stream', exist_ok=True); os.makedirs(tmp, exist_ok=True)
    for f in os.listdir(out + '/stream'): os.remove(f'{out}/stream/{f}')
    q = np.load(land); z, kind, x0, y0 = q['z'], q['kind'], int(q['x0']), int(q['y0']); h, w = z.shape
    low = z.copy()
    for ax in (0, 1):
        for s in (1, 2, 4, 8, 1):
            p = np.pad(low, [(s, s) if k == ax else (0, 0) for k in (0, 1)], 'edge'); n = low.shape[ax]
            low = np.minimum(low, np.minimum(np.take(p, range(0, n), ax), np.take(p, range(2 * s, n + 2 * s), ax)))
    np.save(tmp + '/low.npy', low); say('far land')
    o = np.load(oldland); oz, ok = o['z'], o['kind']; ox, oy = -13282, 5250
    old = {p['name']: p for p in json.load(open(oldlist))['props'] if p['solid']}
    I0, J0 = -((AX - x0) // CELL), -((AY - y0) // CELL); NI, NJ = (x0 + w - AX) // CELL, (y0 + h - AY) // CELL
    top = lambda i, j, wd=1: z[max(0, AY + j * CELL - y0):AY + (j + wd) * CELL - y0, max(0, AX + i * CELL - x0):AX + (i + wd) * CELL - x0]
    city = {(round((p['x'] - 128 - AX) / CELL), round((p['y'] - 128 - AY) / CELL)): n for n, p in old.items()}
    jobs, keep, name = [], [], lambda t, i, j: f'lsland_{t}{i:02d}_{-j:02d}'.replace('-', 'm')
    for (i, j), n in city.items():
        X, Y = AX + i * CELL, AY + j * CELL; a = z[Y - y0:Y + 257 - y0, X - x0:X + 257 - x0]; s0, s1 = max(Y - oy, 0), max(X - ox, 0)
        b = oz[s0:Y + 257 - oy, s1:X + 257 - ox]; a2 = a[a.shape[0] - b.shape[0] if Y < oy else 0:, a.shape[1] - b.shape[1] if X < ox else 0:][:b.shape[0], :b.shape[1]]
        same = a2.shape == b.shape and b.size > 60000 and float(np.abs(a2 - b).max()) < .02
        if same: keep.append(n)
        else: jobs.append((n, X, Y, 256, True, 0.0))
    small, big = 0, 0
    for i in range(I0 - I0 % 2, NI, 2):
        for j in range(J0 - J0 % 2, NJ, 2):
            four = [(i + a, j + b) for a in (0, 1) for b in (0, 1)]
            if AX + i * CELL < x0 or AY + j * CELL < y0 or AX + (i + 2) * CELL > x0 + w or AY + (j + 2) * CELL > y0 + h: continue
            if any(c in city for c in four):
                for c in four:
                    if c not in city and top(*c).max() > DEEPEST: jobs.append((name('n', c[0] + 100, c[1]), AX + c[0] * CELL, AY + c[1] * CELL, 256, True, 0.0)); small += 1
            elif top(i, j, 2).max() > DEEPEST: jobs.append((name('g', i + 100, j), AX + i * CELL, AY + j * CELL, 512, True, 0.0)); big += 1
    far = 0
    for i in range(I0 - I0 % 4, NI, 4):
        for j in range(J0 - J0 % 4, NJ, 4):
            if AX + i * CELL >= x0 and AY + j * CELL >= y0 and top(i, j, 4).size and top(i, j, 4).max() > -3: jobs.append((name('h', i + 100, j), AX + i * CELL, AY + j * CELL, 1024, False, 1.0)); far += 1
    say(len(keep), 'city tiles stay,', len(jobs) - small - big - far, 'city edge tiles made anew,', small, 'of 256 m,', big, 'of 512 m,', far, 'far')
    a = dict(atlas=sp + '/atlas/builder', mould=sp + '/atlas/mould_street', land=land, tmp=tmp, out=out)
    with ProcessPoolExecutor(6, initializer=init, initargs=(a,)) as ex: made = list(ex.map(tile, jobs, chunksize=4))
    json.dump(dict(keep=keep, made=made), open(out + '/made.json', 'w'))
    sys.path.insert(0, vise + '/stream-prop'); import convert_ls_rage9 as C, map_types, rhash
    old_dir = os.environ['LS_OLD_LAND']; rows = []
    for n in keep:                                   # the city's own tiles, as they are
        b = open(f'{old_dir}/{n}.zdr', 'rb').read(); import shutil; shutil.copy(f'{old_dir}/{n}.zdr', f'{out}/stream/{n}.zdr')
        rows.append((n, old[n]['x'], old[n]['y'], struct.unpack_from('<3f', b, 16 + 0x30), struct.unpack_from('<3f', b, 16 + 0x40), True, 256))
    wide = {j[0]: j[3] for j in jobs}
    rows += [(m[0], m[1], m[2], m[3], m[4], m[6], wide[m[0]]) for m in made]
    open(out + '/stream/ls_land.ztyp', 'wb').write(C.archetypes(map_types, open(typ, 'rb').read(), 'prop_am_camera_action_01a', [(r[0], r[3], r[4], LL.TRY[0]) for r in rows], 6000.0))
    json.dump({'format': 'gta6-ocean-bridge-addon-v1', 'replaces_hub': 1, 'props': [dict(name=r[0], visual_hash64=f'0x{rhash.mm3_64(r[0]):016X}', collision_hash64='0x0000000000000000', x=r[1], y=r[2], z=0.0,
              stream={256: 600.0, 512: 850.0, 1024: 7000.0}[r[6]], solid=int(r[5]), rx=0.0, ry=0.0, rz=0.0) for r in rows]}, open(out + '/00_ls_land.json', 'w'), indent=1)
    assert len({r[0] for r in rows}) == len(rows); say(len(rows), 'in the list')
    say(len(made), 'made', round(sum(m[5] for m in made) / 1e6), 'MB, largest', max(m[5] for m in made), 'solid parts', sum(m[7] for m in made))
if __name__ == '__main__': main(*sys.argv[1:])

"""Heights and paints -> solid land tiles for GTA VI, made with AtlasVI's ground builder (GPL-3, used as a tool; run it on your own game's files).

usage: ls_land.py --atlas <AtlasVI source/builder> --mould <folder of moulds.make> --road-mould <same, street pictures> --land land.npz --vise-scripts .. --donor-typ .. --out .. [--box x0 y0 x1 y1]
Every tile is one .zdr with its own collision in it (root + 0xC8), 256 m wide with a point every 2 m. Far tiles are 1,024 m wide, lie a little lower and are not solid."""
import argparse
import ctypes
import json
import os
import struct
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
S0 = 0x50000000
NEAR, FAR = 256, 1024                               # few big pieces: the game holds only about 380 objects at once
TRY = 0x1020000, 0x1D20000, 0x1120000, 0x1000000, 0x1020020, 0x11A0400
ROAD = 0                                             # collision material for hard ground, filled from the bridge donor


def setup(a):
    global A, L, MK, DLL, SOLID, TMP
    A = a
    sys.path.insert(0, a['atlas'])
    import pieces
    MK = pieces.Maker(a['mould'], -30.0)
    DLL = pieces.fast()
    SOLID = os.path.join(a['mould'], 'solid.bin')
    q = np.load(a['land'])
    L = q['z'], q['kind'], int(q['x0']), int(q['y0'])
    global LOW
    LOW = np.load(os.path.join(a['tmp'], 'low.npy'), mmap_mode='r')


def part(x, y, wide, edge, low=False):
    """heights and paints of a square with `edge` metres round it, x and y in the world"""
    Z, K, x0, y0 = L
    Z = LOW if low else Z
    r = np.clip(np.arange(y - edge, y + wide + edge + 1) - y0, 0, Z.shape[0] - 1)
    c = np.clip(np.arange(x - edge, x + wide + edge + 1) - x0, 0, Z.shape[1] - 1)
    z, k = Z[np.ix_(r, c)], K[np.ix_(r, c)]
    W = np.zeros((*k.shape, 4), np.uint8)
    W[..., 3] = 255
    for i in range(3):                              # grass, asphalt, concrete; what is left is sand
        W[..., i][k == i] = 255
    return np.ascontiguousarray(z, '<f4'), np.ascontiguousarray(W)


def solid(z, W, wide, edge, tmp):
    """the collision of one tile, round its own middle"""
    n = wide + 2 * edge + 1
    h = wide / 2
    t = os.path.join(tmp, 'boxes.txt')
    k = DLL.solids(z.ctypes.data, W.ctypes.data, n, n, -h - edge, -h - edge, b'%d %d %016x' % (-h, -h, 1), SOLID, tmp, t)
    if k != 1:
        raise ValueError(f'collision: {k}')
    f = os.path.join(tmp, 'hash_%016x.zbn' % 1)
    B = open(f, 'rb').read()[16:]
    # The builder always makes four squares of 128 m; the first is this tile, the others belong to its neighbours.
    if wide >= 256:
        return B
    P = lambda o: struct.unpack_from('<Q', B, o)[0] - S0
    c = P(P(0x70))
    out = bytearray(B[:c + 0x150])
    out += bytes(-len(out) % 16)

    def add(data):
        at = len(out)
        out.extend(data + bytes(-len(data) % 16))
        return S0 + at
    kid, mat, mark = add(struct.pack('<Q', S0 + c)), add(B[P(0x78):P(0x78) + 64]), add(B[P(0x88):P(0x88) + 16])
    struct.pack_into('<4Q', out, 0x70, kid, mat, mat, mark)
    struct.pack_into('<HH', out, 0x98, 1, 1)
    out[0x20:0x60] = B[c + 0x20:c + 0x60]                       # box and middle
    out[0x14:0x18] = B[c + 0x14:c + 0x18]                       # radius
    return bytes(out)


def embed(S, B):
    """puts a composite bound behind the model's system part and hangs it on the model"""
    S += bytes(-len(S) % 16)
    at = len(S)
    S += B
    P = lambda o: struct.unpack_from('<Q', B, o)[0]

    def move(o):
        v = P(o)
        if v:
            if v >> 28 != 5 or v - S0 >= len(B):
                raise ValueError(f'pointer at {o:#x}: {v:#x}')
            struct.pack_into('<Q', S, at + o, v + at)
        return v - S0
    n = struct.unpack_from('<H', B, 0x98)[0]
    kids = move(0x70)
    for o in (0x78, 0x80, 0x88):
        move(o)
    struct.pack_into('<Q', S, at + 8, 0)            # only the file itself has a page map
    for i in range(n):
        c = move(kids + 8 * i)
        for o in (0x88, 0xB0, 0xF0, 0x118, 0x130, 0x138, 0x148):
            v = move(c + o)
            if o == 0x130:
                move(v + 0x50)
    struct.pack_into('<Q', S, 0xC8, S0 + at)
    # the game hides the WHOLE object by the box of its collision: it has to hold the visible surface too
    lo = [min(a, b) for a, b in zip(struct.unpack_from('<3f', S, 0x30), struct.unpack_from('<3f', S, at + 0x30))]
    hi = [max(a, b) for a, b in zip(struct.unpack_from('<3f', S, 0x40), struct.unpack_from('<3f', S, at + 0x20))]
    mid = [(a + b) / 2 for a, b in zip(lo, hi)]
    for off, v in ((0x20, hi), (0x30, lo), (0x40, mid), (0x50, mid)):
        struct.pack_into('<3f', S, at + off, *v)
    struct.pack_into('<f', S, at + 0x14, sum((a - b) ** 2 for a, b in zip(hi, mid)) ** .5 * 1.0001 + .001)
    return at


def tile(j):
    name, x, y, wide, hard, drop = j
    edge = 16
    z, W = part(x, y, wide, edge, not hard)
    inner = z[edge:-edge, edge:-edge]
    if inner.max() < -22:
        return None
    n = wide + 2 * edge + 1
    zz = np.ascontiguousarray(z - drop, '<f4')
    land = (zz.ctypes.data, W.ctypes.data, n, n, x - edge, y - edge)
    S, G = MK.body(name, 'slod2', x, y, wide, wide, land)
    S = bytearray(S)
    if hard:
        tmp = os.path.join(A['tmp'], str(os.getpid()))
        os.makedirs(tmp, exist_ok=True)
        B = bytearray(solid(z, W, wide, edge, tmp))
        embed(S, B)
        pg = struct.unpack_from('<Q', S, 8)[0] - S0
        S[pg + 8] = 1 if len(S) <= 65536 else 2
    data = MK.file([(name, (S, G))], True)
    with open(os.path.join(A['out'], 'stream', name + '.zdr'), 'wb') as f:
        f.write(data)
    lo, hi = struct.unpack_from('<3f', S, 0x30), struct.unpack_from('<3f', S, 0x40)
    return name, x + wide / 2, y + wide / 2, lo, hi, len(data), hard


def main():
    p = argparse.ArgumentParser()
    for n in ('atlas', 'mould', 'land', 'vise-scripts', 'donor-typ', 'out', 'tmp'):
        p.add_argument('--' + n, required=True)
    p.add_argument('--box', type=float, nargs=4)
    p.add_argument('--try-flags', action='store_true', help='give the tiles different type flags in turn, to find those that make collision work')
    p.add_argument('--jobs', type=int, default=8)
    a = vars(p.parse_args())
    t0 = time.time()
    os.makedirs(os.path.join(a['out'], 'stream'), exist_ok=True)
    q = np.load(a['land'])
    x0, y0, (h, w) = int(q['x0']), int(q['y0']), q['z'].shape
    os.makedirs(a['tmp'], exist_ok=True)
    low = q['z'].copy()                              # distant land: the lowest point within 16 m, so it never shows through the near land
    for ax in (0, 1):
        for step in (1, 2, 4, 8, 1):
            p = np.pad(low, [(step, step) if k == ax else (0, 0) for k in (0, 1)], 'edge')
            n = low.shape[ax]
            low = np.minimum(low, np.minimum(np.take(p, range(0, n), ax), np.take(p, range(2 * step, n + 2 * step), ax)))
    np.save(os.path.join(a['tmp'], 'low.npy'), low)
    jobs = []
    for wide, hard, drop, tag in ((NEAR, True, 0.0, 'n'), (FAR, False, 1.0, 'f')):
        for i in range(x0 // wide, (x0 + w - 1) // wide + 1):
            for k in range(y0 // wide, (y0 + h - 1) // wide + 1):
                x, y = i * wide, k * wide
                if a['box'] and not (x < a['box'][2] and x + wide > a['box'][0] and y < a['box'][3] and y + wide > a['box'][1]):
                    continue
                jobs.append((f'lsland_{tag}{i:02d}_{-k:02d}'.replace('-', 'm'), x, y, wide, hard, drop))
    with ProcessPoolExecutor(a['jobs'], initializer=setup, initargs=(a,)) as ex:
        made = [r for r in ex.map(tile, jobs, chunksize=4) if r]
    sys.path.insert(0, HERE)
    sys.path.insert(0, os.path.join(a['vise_scripts'], 'stream-prop'))
    import convert_ls_rage9 as C
    import map_types
    import rhash
    def flag(r):
        return TRY[int(r[1] // NEAR + 3 * (r[2] // NEAR)) % len(TRY)] if a['try_flags'] and r[6] else TRY[0]
    with open(os.path.join(a['out'], 'stream', 'ls_land.ztyp'), 'wb') as f:
        f.write(C.archetypes(map_types, open(a['donor_typ'], 'rb').read(), 'prop_am_camera_action_01a', [(r[0], r[3], r[4], flag(r)) for r in made], 6000.0))
    with open(os.path.join(a['out'], '00_ls_land.json'), 'w') as f:
        json.dump({'format': 'gta6-ocean-bridge-addon-v1', 'replaces_hub': 1, 'props': [
            dict(name=r[0], visual_hash64=f'0x{rhash.mm3_64(r[0]):016X}', collision_hash64='0x0000000000000000', x=r[1], y=r[2], z=0.0,
                 stream=600.0 if r[6] else 6000.0, solid=int(r[6]), rx=0.0, ry=0.0, rz=0.0) for r in made]}, f, indent=1)
    json.dump([dict(name=r[0], x=r[1], y=r[2], solid=r[6], flags=hex(flag(r))) for r in made], open(os.path.join(a['out'], 'tiles.json'), 'w'), indent=1)
    print(len(made), 'tiles', sum(r[6] for r in made), 'solid', round(sum(r[5] for r in made) / 1e6, 1), 'MB', 'largest', max(r[5] for r in made), round(time.time() - t0, 1), 's')


if __name__ == '__main__':
    main()

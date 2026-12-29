"""Opens the Draper freeway's railing where our ramps join: patched local copies of the player's own two deck models and their
collision, loaded from mods/stream/. The game's archives are never touched.

usage: ls_opening.py <scratch folder> [write]"""
import glob
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ls_bridge as B
SP = sys.argv[1]
sys.path.insert(0, SP + '/zm')
os.chdir(SP + '/zm')
import geo


# the loader takes collision by name only
NAMES = {'9f674be0c135fb0d': 'lo_fts_02_17', '2b33eb003eafe0e7': 'lo_fts_02_34', '5f7c2acb803db160': 'lo_fts_02_14', 'ecf6f0b1f3f86822': 'lo_fts_02_55', '73f73306fee9d204': 'hi@lo_fts_02_29',
         '868708728693b48f': 'hi@lo_fts_02_26', '9e62c52590a041d8': 'hi@lo_fts_02_27', 'f3c8cd0ec7dcb24a': 'hi@lo_fts_02_30'}


def picked(t):
    """railing triangles in the two openings: all of it outside the inner foot line and above the road"""
    got = np.zeros(len(t), bool)
    part = np.zeros(len(t), bool)
    x, y, z = t[..., 0], t[..., 1], t[..., 2]
    for line, (a, b), s in ((B.NORTH, B.OPEN[0], 1), (B.SOUTH, B.OPEN[1], -1)):
        l = line[::-1]
        foot, road = np.interp(x, l[:, 0], l[:, 1]), np.interp(x, l[:, 0], l[:, 2])
        rail = ((y - foot) * s > -.06).all(1) & ((y - foot) * s < 1.3).all(1) & (z > road - .20).all(1) & (z.max(1) > (road + .035).max(1))
        inside = (x < a + .3).all(1) & (x > b - .3).all(1)
        touch = (x.min(1) < a) & (x.max(1) > b)
        got |= rail & inside
        part |= rail & touch & ~inside
    return got, part


def standing(t):
    """solid triangles in the openings that a wheel or a bumper could meet: anything rising above the road, however far down it reaches"""
    got = np.zeros(len(t), bool)
    part = np.zeros(len(t), bool)
    x, y, z = t[..., 0], t[..., 1], t[..., 2]
    for line, (a, b), s in ((B.NORTH, B.OPEN[0], 1), (B.SOUTH, B.OPEN[1], -1)):
        l = line[::-1]
        foot, road = np.interp(x, l[:, 0], l[:, 1]), np.interp(x, l[:, 0], l[:, 2])
        u = (y - foot) * s
        rail = (u > -.8).all(1) & (u < 2.0).all(1) & ((z - road).max(1) > .07) & ((z - road).max(1) < 2.5)
        inside = (x < a + .3).all(1) & (x > b - .3).all(1)
        got |= rail & inside
        part |= rail & (x.min(1) < a) & (x.max(1) > b) & ~inside
    return got, part


def main(write):
    out = SP + '/opening'
    os.makedirs(out, exist_ok=True)
    left = []
    for n in ('lo_fts_road_bridge_long_b', 'lo_fts_road_bridge_long2'):
        raw = open(f'dr/{n}.#dr', 'rb').read()
        d, ss, total = bytearray(raw), None, 0
        for g, sh, t, at, ok in geo.tris(n):
            got, part = standing(t)
            total += got.sum()
            left += [(n[-6:], g, *np.round(t[i].min(0), 1), *np.round(t[i].max(0), 1)) for i in np.flatnonzero(part)]
            for o in at[got]:
                w = struct.unpack_from('<I', d, o)[0]
                a = w & 127
                struct.pack_into('<I', d, o, (w >> 21 << 21) | a | a << 7 | a << 14)
        o_, r, dw, ss = geo.dr.load(n)
        print(n, 'railing triangles taken out', total, 'system part', ss, 'of', len(d))
        if write:
            sys.path.insert(0, os.environ['OB_REF'] + '/ref/VISE/scripts/stream-prop')
            import rsc8
            open(f'{out}/{n}.zdr', 'wb').write(rsc8.resource(bytes(d[:ss]), bytes(d[ss:]), 0xB, 1))
    for f in sorted(glob.glob('bn/*.#bn')):
        b = open(f, 'rb').read(0x40)
        hi, lo = struct.unpack_from('<3f', b, 0x20), struct.unpack_from('<3f', b, 0x30)
        if not (lo[0] < -6550 and hi[0] > -6710 and lo[1] < 5360 and hi[1] > 5305 and hi[2] > 16):
            continue
        d, total, mix = bytearray(open(f, 'rb').read()), 0, 0
        for c, t, at in geo.solid(f):
            if at is None:
                continue
            got, part = standing(t)
            left += [(os.path.basename(f)[7:15], hex(c), *np.round(t[i].min(0), 1), *np.round(t[i].max(0), 1)) for i in np.flatnonzero(part)]
            if not got.any():
                continue
            n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
            flat = np.flatnonzero(~got & (n[:, 2] > .9 * np.linalg.norm(n, axis=1)))
            mid = t.mean(1)
            for i in np.flatnonzero(got):                       # becomes a second copy of the nearest road triangle
                if not len(flat):
                    mix += 1
                    continue
                j = flat[np.argmin(((mid[flat] - mid[i]) ** 2).sum(1))]
                d[at[i]:at[i] + 16] = d[at[j]:at[j] + 16]
                total += 1
        if total or mix:
            h = os.path.basename(f)[7:23]
            print('collision', h, 'taken out', total, 'without a neighbour', mix)
            if write:
                import rsc8
                open(f'{out}/{NAMES[h]}.zbn', 'wb').write(rsc8.resource(bytes(d), b'', 2, 0xF))
    print('reaching out of the openings:', len(left))
    for l in sorted(set(left))[:40]:
        print('  ', *l)


if __name__ == '__main__':
    main(len(sys.argv) > 2)

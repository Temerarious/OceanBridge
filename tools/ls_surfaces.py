"""Gives our collision its real surface: road grip and dust on roads and pavements, grass and sand only where GTA V has them.

usage: ls_surfaces.py city <folder of .zdr> <placement list> <folder of labelled triangles> [write]     (PART=0/4 in the environment: a quarter)
       ls_surfaces.py road <folder of .zdr> [write]           everything in it is road

Changes only the surface table and the triangles' numbers, in place; running it again gives the same result."""
import collections
import glob
import json
import os
import struct
import sys

import numpy as np

S, HEAD = 0x50000000, 16
ROAD, GRASS, SAND = 0x4000004C9B, 0x5DEF, 0x1084       # the freeway deck's own, and the two our land uses
SHIFT = np.array([-10850.0, 9090.0, 0.0])
IS_SAND = set(range(18, 25))
IS_SOFT = IS_SAND | set(range(31, 55))


def meshes(b):
    P = lambda x: struct.unpack_from('<Q', b, HEAD + x)[0]
    r = P(0xC8)
    if r >> 28 != 5:
        return []
    r -= S
    if b[HEAD + r + 0x10] != 6:
        return []
    n, k = struct.unpack_from('<H', b, HEAD + r + 0x98)[0], P(r + 0x70) - S
    return [c for c in (P(k + 8 * i) - S for i in range(n)) if b[HEAD + c + 0x10] == 5]


def triangles(b, c):
    P = lambda x: struct.unpack_from('<Q', b, HEAD + c + x)[0] - S + HEAD
    nv, nt = struct.unpack_from('<2I', b, HEAD + c + 0xD0)
    q, mid = np.frombuffer(b, '<f4', 3, HEAD + c + 0x90), np.frombuffer(b, '<f4', 3, HEAD + c + 0xA0)
    V = np.frombuffer(b, '<i2', 3 * nv, P(0xB0)).reshape(-1, 3) * q.astype(float) + mid
    return V[np.frombuffer(b, '<u2', 8 * nt, P(0x88)).reshape(-1, 8)[:, 2:5].astype(int)]


def put(b, c, kinds, which):
    """kinds: one or two surfaces; the table has room for two before the numbers start"""
    P = lambda x: struct.unpack_from('<Q', b, HEAD + c + x)[0] - S + HEAD
    tab, num = P(0xF0), P(0x118)
    assert num - tab >= 16 and len(kinds) <= 2 and struct.unpack_from('<I', b, HEAD + c + 0xD4)[0] == len(which)
    struct.pack_into('<2Q', b, tab, *(list(kinds) + [0])[:2])
    struct.pack_into('<I', b, HEAD + c + 0x120, len(kinds))
    b[num:num + len(which)] = np.asarray(which, np.uint8).tobytes()


class Labels:
    def __init__(self, folder):
        z = [np.load(f) for f in glob.glob(folder + '/*.npz')]
        self.c = np.concatenate([x['t'].mean(1) for x in z]) + SHIFT
        self.m = np.concatenate([x['m'] for x in z])
        self.cell = 2.0
        self.key = self.keys(np.floor(self.c / self.cell).astype(np.int64))
        o = np.argsort(self.key, kind='stable')
        self.key, self.c, self.m = self.key[o], self.c[o], self.m[o]

    @staticmethod
    def keys(i):
        return ((i[..., 0] + 50000) << 42) + ((i[..., 1] + 50000) << 21) + i[..., 2] + 50000

    def at(self, p):
        """(label, distance) of the nearest labelled triangle, up to about two metres off"""
        best, lab = np.full(len(p), np.inf), np.full(len(p), -1)
        g = np.floor(p / self.cell).astype(np.int64)
        for d in np.ndindex(3, 3, 3):
            k = self.keys(g + np.array(d) - 1)
            a, b = np.searchsorted(self.key, k), np.searchsorted(self.key, k, 'right')
            n = b - a
            i = np.repeat(np.arange(len(p)), n)
            if not len(i):
                continue
            j = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n) + np.repeat(a, n)
            e = np.linalg.norm(self.c[j] - p[i], axis=1)
            o = np.lexsort((e, i))
            i, j, e = i[o], j[o], e[o]
            f = np.r_[True, i[1:] != i[:-1]]
            i, j, e = i[f], j[f], e[f]
            u = e < best[i]
            best[i[u]], lab[i[u]] = e[u], self.m[j[u]]
        return lab, best


def main(a):
    write = a[-1] == 'write'
    L = Labels(a[3]) if a[0] == 'city' else None
    at = {p['name']: (p['x'], p['y'], p['z']) for p in json.load(open(a[2]))['props']} if L else {}
    area, exact, seen, files = collections.Counter(), 0, 0, 0
    part, parts = (int(x) for x in os.environ.get('PART', '0/1').split('/'))     # PART=0/4 ... 3/4 share the work
    for f in sorted(glob.glob(a[1] + '/*.zdr'))[part::parts]:
        with open(f, 'rb') as h:
            b = bytearray(h.read())
        ch = meshes(b)
        if not ch:
            continue
        files += 1
        for c in ch:
            t = triangles(b, c)
            w = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) / 2
            if L is None:
                put(b, c, [ROAD], np.zeros(len(t)))
                area['road'] += w.sum()
                continue
            m, d = L.at(t.mean(1) + np.array(at[os.path.basename(f)[:-4]]))
            exact, seen = exact + int((d < .05).sum()), seen + len(t)
            soft, sand = np.isin(m, list(IS_SOFT)), np.isin(m, list(IS_SAND))
            other = SAND if w[sand].sum() > w[soft & ~sand].sum() else GRASS
            put(b, c, [ROAD, other] if soft.any() else [ROAD], soft)
            area['road and hard'] += w[~soft].sum()
            area['sand' if other == SAND else 'grass and soil'] += w[soft].sum()
        if write:
            with open(f, 'wb') as h:
                h.write(b)
    print(files, 'files', {k: round(float(v)) for k, v in area.items()}, f'matched exactly {exact} of {seen}' if seen else '', 'written' if write else 'dry run')


if __name__ == '__main__':
    main(sys.argv[1:])

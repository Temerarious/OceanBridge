"""GTA V static collision (.ybn) -> a GTA VI fragment (.zft) whose collision mesh is the original one.

The donor is a stock bridge fragment. Its first mesh bound gets the new triangles, the others shrink to
one tiny triangle inside it. The mesh records are the ones GTA VI's own bounds use: 16-bit vertices,
16-byte polygons with neighbours and edge angles, and a quantised box tree.
"""
import struct
import zlib

import numpy as np

S = 0x50000000
MESH, BOX, COMPOSITE = 5, 3, 6


# ---- GTA V ----------------------------------------------------------------------------------------

def read_ybn(path):
    """[(points n x 3 in world metres, triangles m x 3)] of every mesh in the file."""
    raw = open(path, 'rb').read()
    if raw[:4] != b'RSC7':
        raise ValueError('not an RSC7 file')
    d = zlib.decompress(raw[16:], -15)
    P = lambda o: struct.unpack_from('<Q', d, o)[0] & 0xFFFFFFF
    root = [0]
    if d[0x10] == 10:
        n, at = struct.unpack_from('<H', d, 0xA0)[0], P(0x70)
        root = [P(at + 8 * i) for i in range(n)]
    out = []
    for c in root:
        if d[c + 0x10] not in (4, 8):
            continue
        q, mid = np.frombuffer(d, '<f4', 3, c + 0x90), np.frombuffer(d, '<f4', 3, c + 0xA0)
        nv, nr = struct.unpack_from('<II', d, c + 0xD0)
        V = np.frombuffer(d, '<i2', 3 * nv, P(c + 0xB0)).reshape(-1, 3).astype(np.float64) * q + mid
        R = np.frombuffer(d, np.uint8, 16 * nr, P(c + 0x88)).reshape(-1, 16)
        kind = R[:, 0] & 7
        w = R.copy().view('<u2').reshape(-1, 8)
        tri = (w[kind == 0][:, 2:5] & 0x7FFF).astype(np.int64)
        pts, tris, base = [V], [tri], len(V)
        for r in w[kind == 3]:                      # a box is stored as four of its corners
            a, b, c_, e = V[r[2:6].astype(np.int64)]
            mid_ = (a + b + c_ + e) / 4
            p = np.array([a, b, c_, e, 2 * mid_ - a, 2 * mid_ - b, 2 * mid_ - c_, 2 * mid_ - e])
            # corners i and j (< 4) lie across a face from each other; 4 + i is opposite to i
            f = []
            for i, j, k, l in ((0, 1, 2, 3), (0, 2, 1, 3), (0, 3, 1, 2)):
                f += [(i, 4 + k, j), (i, j, 4 + l), (4 + i, k, 4 + j), (4 + i, 4 + j, l)]
            f = np.array(f)
            m = p.mean(0)
            out_ = np.einsum('ij,ij->i', np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]]), p[f].mean(1) - m) < 0
            f[out_] = f[out_][:, [0, 2, 1]]
            pts.append(p)
            tris.append(f + base)
            base += 8
        for r8 in R[(kind == 2) | (kind == 4)]:     # capsules and cylinders: a six-sided post
            i1, i2 = struct.unpack_from('<H', r8, 2)[0], struct.unpack_from('<H', r8, 8)[0]
            rad = struct.unpack_from('<f', r8, 4)[0]
            if i1 >= nv or i2 >= nv or not 0 < rad < 20:
                continue
            a, b = V[i1], V[i2]
            ax = b - a
            if np.linalg.norm(ax) < 1e-3:
                continue
            ax = ax / np.linalg.norm(ax)
            u = np.cross(ax, [1, 0, 0] if abs(ax[0]) < .9 else [0, 1, 0])
            u /= np.linalg.norm(u)
            v = np.cross(ax, u)
            ring = np.array([np.cos(t) * u + np.sin(t) * v for t in np.arange(6) * np.pi / 3]) * rad
            f = []
            for i in range(6):
                j = (i + 1) % 6
                f += [(i, j, 6 + j), (i, 6 + j, 6 + i)]
            f += [(0, i + 1, i) for i in range(1, 5)] + [(6, 6 + i, 7 + i) for i in range(1, 5)]
            pts.append(np.concatenate([a + ring, b + ring]))
            tris.append(np.array(f) + base)
            base += 12
        out.append((np.concatenate(pts), np.concatenate(tris)))
    return out


def weld(meshes, origin):
    p = np.concatenate([m[0] for m in meshes]) - origin
    b = np.cumsum([0] + [len(m[0]) for m in meshes[:-1]])
    t = np.concatenate([m[1] + x for m, x in zip(meshes, b)])
    u, inv = np.unique(np.round(p, 3), axis=0, return_inverse=True)
    t = inv.reshape(-1)[t]
    t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]
    a = np.linalg.norm(np.cross(u[t[:, 1]] - u[t[:, 0]], u[t[:, 2]] - u[t[:, 0]]), axis=1) > 1e-5
    t = np.unique(t[a], axis=0)
    used, inv = np.unique(t, return_inverse=True)
    return u[used], inv.reshape(-1, 3)


# ---- GTA VI ---------------------------------------------------------------------------------------

class Out:
    def __init__(self, data):
        self.d = bytearray(data)

    def put(self, b):
        self.d += bytes(-len(self.d) % 16)
        at = len(self.d)
        self.d += b
        return S + at


def tree(lo, hi):
    """Box tree over triangles, at most four in a leaf: (order, [(lo, hi, first, count)]). Inner nodes
    have count 0 and `first` = how many nodes their branch holds."""
    order, nodes = [], []

    def go(ix):
        me = len(nodes)
        a, b = lo[ix].min(0), hi[ix].max(0)
        nodes.append([a, b, 0, 0])
        if len(ix) <= 4:
            nodes[me][2:] = [len(order), len(ix)]
            order.extend(ix.tolist())
            return
        ax = int((b - a).argmax())
        h = len(ix) // 2
        s = ix[np.argpartition(lo[ix, ax] + hi[ix, ax], h)]
        go(s[:h])
        go(s[h:])
        nodes[me][2] = len(nodes) - me
    go(np.arange(len(lo)))
    return np.array(order), nodes


def put_tree(o, nodes):
    a, b = nodes[0][0], nodes[0][1]
    mid = (a + b) / 2
    q = np.maximum((b - a) / 2, .01) / 32760
    lo = np.maximum(-32768, np.floor((np.array([n[0] for n in nodes]) - mid) / q) - 1).astype('<i2')
    hi = np.minimum(32767, np.ceil((np.array([n[1] for n in nodes]) - mid) / q) + 1).astype('<i2')
    fc = np.array([n[2:] for n in nodes], '<u2')
    if max(n[2] for n in nodes) > 0xFFFF:
        raise ValueError('too many tree nodes')
    rec = np.concatenate([lo.view('<u2'), hi.view('<u2'), fc], 1).astype('<u2').tobytes()
    p = o.put(rec)
    h = struct.pack('<3fI3ff3ff3fI3fI', *a, 1, *b, .005, *mid, .0025, *(1 / q), 0x4B47FE70, *q, 0x33A3D852)
    return o.put(h + struct.pack('<QII', p, len(nodes), len(nodes)) + bytes(16))


def head(o, at, lo, hi):
    mid = (lo + hi) / 2
    for k in range(3):
        for off, v in ((0x20, hi[k]), (0x30, lo[k]), (0x40, mid[k]), (0x50, mid[k])):
            struct.pack_into('<f', o.d, at + off + 4 * k, float(v))
    struct.pack_into('<f', o.d, at + 0x14, float(np.linalg.norm(hi - mid)) * 1.0001 + .001)


def mesh(o, at, V, T):
    """Turns the mesh bound at `at` into these triangles, its material and marks kept."""
    if len(V) > 65000 or len(T) > 65000:
        raise ValueError(f'{len(V)} points, {len(T)} triangles: too many for one mesh')
    mid = (V.min(0) + V.max(0)) / 2
    q = np.maximum((V.max(0) - V.min(0)) / 2, .01) / 32766
    I = np.clip(np.rint((V - mid) / q), -32767, 32767).astype('<i2')
    V = I * q + mid
    P = V[T]
    order, nodes = tree(P.min(1) - .002, P.max(1) + .002)
    T, P = T[order], P[order]
    N = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    edge = {}
    for i, (a, b, c) in enumerate(T.tolist()):
        edge[a, b], edge[b, c], edge[c, a] = i, i, i
    rec = bytearray(16 * len(T))
    for i, t in enumerate(T.tolist()):
        struct.pack_into('<3H', rec, 16 * i + 4, *t)
        for k in range(3):
            j = edge.get((t[(k + 1) % 3], t[k]))
            if j is None or j == i:
                struct.pack_into('<H', rec, 16 * i + 10 + 2 * k, 0xFFFF)
                continue
            s = (P[j] - P[i, 0]) @ N[i]
            up = s[np.abs(s).argmax()]
            an = float(np.degrees(np.arccos(np.clip(N[i] @ N[j], -1, 1))))
            rec[16 * i + k] = (255 if an > 1 else 0) if up > 0 else int(an / 180 * 255)
            struct.pack_into('<H', rec, 16 * i + 10 + 2 * k, j)
    d = o.d
    u64 = lambda x: struct.unpack_from('<Q', o.d, at + x)[0]
    tag = bytes(d[u64(0x138) - S:u64(0x138) - S + 8])
    mat = bytes(d[u64(0xF0) - S:u64(0xF0) - S + 8])
    ptr = {0x88: o.put(bytes(rec)), 0xB0: o.put(I.tobytes()), 0xF0: o.put(mat), 0x118: o.put(bytes(len(T))),
           0x130: put_tree(o, nodes), 0x138: o.put(tag), 0x148: o.put(struct.pack('<2H', 0, len(T)))}
    d = o.d
    for x in range(0x70, 0x150, 8):
        if x not in (0x80, 0x90, 0x98, 0xA0, 0xA8, 0xD0, 0xD8) and u64(x) >> 28 == 5:
            struct.pack_into('<Q', d, at + x, 0)
    for x, v in ptr.items():
        struct.pack_into('<Q', d, at + x, v)
    for x, v in ((0x84, len(V)), (0xD0, len(V)), (0xD4, len(T)), (0x120, 1), (0x140, 1), (0x144, 2)):
        struct.pack_into('<I', d, at + x, v)
    struct.pack_into('<3f', d, at + 0x90, *q)
    struct.pack_into('<3f', d, at + 0xA0, *mid)
    head(o, at, nodes[0][0], nodes[0][1])
    return nodes[0][0], nodes[0][1]


def find_composite(d):
    for c in range(0, len(d) - 0xB0, 16):
        if d[c + 0x10] == COMPOSITE and d[c + 0x11] == 1:
            n, k = struct.unpack_from('<H', d, c + 0x98)[0], struct.unpack_from('<Q', d, c + 0x70)[0] - S
            if 0 < n < 200 and 0 < k < len(d) - 8 * n:
                ch = [x - S for x in struct.unpack_from(f'<{n}Q', d, k)]
                if all(0 < x < len(d) for x in ch):
                    return c, ch
    raise ValueError('no composite bound')

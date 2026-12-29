"""GTA V drawable (.glb from OpenRAGE) -> GTA VI .zdr with one real, tiling texture per material.

Replaces the 4x4 district atlas of convert_los_santos.py. The donors are stock GTA VI building
shells: every GTA V material goes into its own geometry + shader slot of the standard building
shader, so brick and asphalt tile natively.
"""
import collections
import hashlib
import io
import json
import math
import os
import struct
import sys

import numpy as np

BUILDING_SHADER = 0xBCF03FC1
DIFFUSE, SPECULAR, BUMP, DETAIL, TINT = 0xC8E8C282, 0xC6F46E79, 0x1E77BF4C, 0x739E3D0D, 0x2C8D7182
PLAIN_LAYOUT = ((0, 16), (4, 41), (24, 28), (28, 38))
CONST_AT, CONST_LEN = 8, 240  # the shader's number parameters, the same layout in all 5,760 stock uses checked
UV_LIMIT = 3.98               # stock texture coordinates are 16-bit over +-4
DRAWABLE_SYS_NIBBLE, DRAWABLE_GFX_NIBBLE = 0xB, 0x1


def tools(vise_scripts):
    for d in ('stream-prop', 'stream-texture'):
        p = os.path.join(vise_scripts, d)
        if p not in sys.path:
            sys.path.insert(0, p)
    import drawable_write
    import zdr
    drawable_write.vertex_buffer = _vertex_buffer
    return drawable_write, zdr


# ---- donors ---------------------------------------------------------------------------------------

def system_size(data, zdr):
    """Where the graphics part starts: the only place that puts every index buffer on its header."""
    r = zdr.Resource(data, len(data))
    r.gfx = bytearray(len(data))
    geoms = [g for l in zdr.Drawable(r).lods if l for m in l for g in m.geometries]
    end = max(max(g.vb.data + g.vb.count * 4, g.ib.data + g.ib.count * g.ib.stride) for g in geoms)
    hits = []
    for ss in range((len(data) - end) // 16 * 16, 0, -16):
        ok = True
        for g in geoms:
            flags, tris, _ = struct.unpack_from('<3I', data, ss + g.ib.data)
            if flags >> 30 != 2 or tris != zdr.u32(r.sys, g.desc + 8) >> 16 | 0:
                ok = False
                break
        if ok:
            hits.append(ss)
            if len(hits) > 1:
                break
    if len(hits) != 1:
        raise ValueError(f'{len(hits)} possible system sizes')
    return hits[0]


class Donor:
    def __init__(self, path, dw, zdr, wide=False):
        self.path = path
        self.data = open(path, 'rb').read()
        self.sys_size = system_size(self.data, zdr)
        r = zdr.Resource(self.data, self.sys_size)
        d = zdr.Drawable(r)
        lods = [l for l in d.lods if l]
        if len(lods) != 1 or len(lods[0]) != 1:
            raise ValueError('donor needs one level of detail with one model')
        m = lods[0][0]
        sl = r.sp(d.group + 16)
        recs = [dw.texture_records(r, r.sp(sl + i * 8)) for i in range(d.shader_count)]
        own = collections.Counter(v for t in recs for v in t.values() if v is not None)
        self.slots, self.cuts, self.tinted = [], [], set()   # cuts: the same material with a cut-out picture
        for s, g in zip(m.shaders, m.geometries):
            t = recs[s]
            if d.shader_names[s] != BUILDING_SHADER or m.shaders.count(s) != 1 or t.get(TINT) is not None and not wide:
                continue
            if any(t.get(k) is None for k in (DIFFUSE, SPECULAR, BUMP, DETAIL)) or any(own[v] > 1 for v in t.values() if v is not None):
                continue
            kind = r.sys[r.sp(sl + s * 8) + 0x39]        # 3: a cut-out surface
            if kind not in ((0, 3) if wide else (0,)):
                continue
            if tuple((a, e) for a, _, _, e in g.slots) == PLAIN_LAYOUT:
                (self.cuts if kind else self.slots).append(s)
                if t.get(TINT) is not None:
                    self.tinted.add(s)
        self.geometries = len(m.geometries)


# ---- mesh -----------------------------------------------------------------------------------------

class NMesh:
    """What drawable_write needs of a mesh, in numpy where it matters."""

    def __init__(self, pos, nrm, uv, tris):
        self.p, self.n, self.t = pos, nrm, uv
        self.pos = [tuple(x) for x in pos.tolist()]
        self.nrm = [tuple(x) for x in nrm.tolist()]
        self.uv = [tuple(x) for x in uv.tolist()]
        self.tris = [tuple(x) for x in tris.tolist()]

    def bounds(self):
        return tuple(self.p.min(0).tolist()), tuple(self.p.max(0).tolist())


def _vertex_buffer(old_vb, slots, mesh, colours):
    """drawable_write.vertex_buffer in numpy; parts it does not know keep the donor's first value
    (only the geometries that draw nothing have such parts)."""
    n = len(mesh.pos)
    pos = np.asarray(mesh.pos, np.float64)
    order = sorted(slots, key=lambda s: s[1])
    offsets, at = {}, 128
    for s, _, size, _ in order:
        offsets[s] = at
        at += n * size
    out = bytearray(at)
    out[:128] = old_vb[:128]
    lo, scale, parts = [], [], []
    for axis, bits in ((2, 24), (1, 24), (0, 16)):
        v = pos[:, axis]
        mn, mx = float(v.min()), float(v.max())
        sc = (mx - mn) / ((1 << bits) - 1) if mx > mn else 1e-9
        lo.append(mn)
        scale.append(sc)
        parts.append(np.clip(np.rint((v - mn) / sc), 0, (1 << bits) - 1).astype(np.uint64))
    for s, _, size, enc in order:
        o = offsets[s]
        if s == 0:
            raw = (parts[0] & 0xFFFFFF) << np.uint64(8) | (parts[1] & 0xFF) | ((parts[1] >> np.uint64(8)) & 0xFFFF) << np.uint64(32) | (parts[2] & 0xFFFF) << np.uint64(48)
            raw = raw.astype('<u8').tobytes()
        elif s == 4 and size == 4:
            v = np.asarray(mesh.nrm, np.float64)
            v = v / np.maximum(np.abs(v).sum(1, keepdims=True), 1e-9)
            x, y = v[:, 0].copy(), v[:, 1].copy()
            neg = v[:, 2] < 0
            fx, fy = (1 - np.abs(y)) * np.where(x >= 0, 1, -1), (1 - np.abs(x)) * np.where(y >= 0, 1, -1)
            x, y = np.where(neg, fx, x), np.where(neg, fy, y)
            q = [np.clip(np.rint((c * .5 + .5) * 1023), 0, 1023).astype(np.uint32) for c in (x, y)]
            raw = (q[0] | q[1] << np.uint32(10) | np.uint32(0x800 << 20)).astype('<u4').tobytes()
        elif s == 28 and enc == 38 and size == 4:
            raw = np.clip(np.rint(np.asarray(mesh.uv, np.float64) / 4.0 * 32767), -32767, 32767).astype('<i2').tobytes()
        elif s == 28 and enc == 16 and size == 8:
            raw = np.asarray(mesh.uv, '<f4').tobytes()
        else:
            raw = (colours.get(s) or bytes(size))[:size].ljust(size, b'\0') * n
        out[o:o + n * size] = raw
    old = {off: s for s, off, _, _ in slots}
    for w_at in range(0, 92, 4):
        w = struct.unpack_from('<I', old_vb, w_at)[0]
        if w:
            struct.pack_into('<I', out, w_at, offsets[old[w >> 7]] << 7 | (w & 0x7F))
    struct.pack_into('<3f', out, 96, *lo)
    struct.pack_into('<I', out, 108, 0)
    struct.pack_into('<3f', out, 112, *scale)
    return bytes(out), offsets, sum(s[2] for s in slots) // 4


def read_glb(path):
    raw = open(path, 'rb').read()
    if raw[:4] != b'glTF':
        raise ValueError('not a .glb')
    n = struct.unpack_from('<I', raw, 12)[0]
    g = json.loads(raw[20:20 + n])
    return g, raw[28 + n:]


COMP = {5120: 'i1', 5121: 'u1', 5122: '<i2', 5123: '<u2', 5125: '<u4', 5126: '<f4'}
WIDTH = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}


def accessor(g, blob, i):
    a = g['accessors'][i]
    v = g['bufferViews'][a['bufferView']]
    dt, w = np.dtype(COMP[a['componentType']]), WIDTH[a['type']]
    at, st = v.get('byteOffset', 0) + a.get('byteOffset', 0), v.get('byteStride', dt.itemsize * w)
    out = np.lib.stride_tricks.as_strided(np.frombuffer(blob, np.uint8, offset=at)[:], (a['count'], dt.itemsize * w), (st, 1))
    out = np.ascontiguousarray(out).view(dt).reshape(a['count'], w)
    return out[:, 0] if w == 1 else out


def by_place(pos, tris):
    """The order of the triangles by where they lie (Morton). The game draws and leaves out groups of 128 triangles
    in the order of the list: unsorted, a group reaches over the whole model and parts vanish at some angles."""
    if len(tris) < 2:
        return np.arange(len(tris))
    c = pos[tris].mean(1)
    lo = c.min(0)
    q = ((c - lo) / max(float(np.ptp(c, axis=0).max()), 1e-6) * 1023).astype(np.uint64)
    key = np.zeros(len(c), np.uint64)
    for bit in range(10):
        for ax in range(3):
            key |= ((q[:, ax] >> np.uint64(bit)) & np.uint64(1)) << np.uint64(3 * bit + ax)
    return np.argsort(key, kind='stable')


def fit_uvs(pos, nrm, uv, tris):
    """Moves every triangle's texture coordinates by whole tiles into the engine's range. Edges that
    span too many tiles are halved, decided per edge so that neighbours split alike and no cracks open."""
    limit = 2 * UV_LIMIT - 1.0
    P, N, T = pos[tris].astype(np.float64), nrm[tris].astype(np.float64), uv[tris].astype(np.float64)
    T = np.nan_to_num(T)
    for _ in range(40):
        span = np.stack([np.abs(T[:, k] - T[:, (k + 1) % 3]).max(1) for k in range(3)], 1)
        k = span.argmax(1)
        bad = span.max(1) > limit
        if not bad.any() or len(P) > 60000:
            break
        idx, kb = np.nonzero(bad)[0], k[bad]
        a, b, c = kb, (kb + 1) % 3, (kb + 2) % 3
        new = []
        for X in (P, N, T):
            A, B_, C = X[idx, a], X[idx, b], X[idx, c]
            M = (A + B_) / 2
            new.append(np.concatenate([X[~bad], np.stack([A, M, C], 1), np.stack([M, B_, C], 1)]))
        P, N, T = new
    T = T - np.floor((T.min(1, keepdims=True) + T.max(1, keepdims=True)) / 2)
    T = np.clip(T, -UV_LIMIT, UV_LIMIT)
    # triangles face the way their normals do
    f = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    flip = (f * N.sum(1)).sum(1) < 0
    for X in (P, N, T):
        X[flip] = X[flip][:, [0, 2, 1]]
    area = np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1) > 1e-7
    P, N, T = P[area], N[area], T[area]
    flat = np.concatenate([np.round(P.reshape(-1, 3), 4), np.round(N.reshape(-1, 3), 3), np.round(T.reshape(-1, 2), 5)], 1)
    u, inv = np.unique(flat, axis=0, return_inverse=True)
    tris = inv.reshape(-1, 3)
    return u[:, :3], u[:, 3:6], u[:, 6:8], tris[by_place(u[:, :3], tris)]


def model_parts(glb):
    """[(material name, image bytes or None, pos, nrm, uv, tris)], one per material."""
    lay = glb.replace('/glb/', '/lay/')[:-4] + '.npz'       # blended ground, sorted by its layers (names only: the pictures are shared ones)
    g, blob = read_glb(glb)
    if '/glb/' in glb and os.path.exists(lay):
        inner = {}
        for m in g['materials']:
            tex = m.get('pbrMetallicRoughness', {}).get('baseColorTexture')
            if tex is not None:
                v = g['bufferViews'][g['images'][g['textures'][tex['index']]['source']]['bufferView']]
                inner[m.get('name', '').lower()] = blob[v.get('byteOffset', 0):v.get('byteOffset', 0) + v['byteLength']]
        q = np.load(lay)
        return [(str(n), inner.get(str(n).lower()), q[f'p{i}'], q[f'n{i}'], q[f'u{i}'], q[f't{i}'].astype(np.int64)) for i, n in enumerate(q['names'])]
    groups = collections.OrderedDict()
    for me in g.get('meshes', []):
        for p in me['primitives']:
            if p.get('mode', 4) != 4 or 'POSITION' not in p['attributes']:
                continue
            A = p['attributes']
            pos = accessor(g, blob, A['POSITION'])
            nrm = accessor(g, blob, A['NORMAL']) if 'NORMAL' in A else np.tile([0., 0., 1.], (len(pos), 1))
            uv = accessor(g, blob, A['TEXCOORD_0']) if 'TEXCOORD_0' in A else np.zeros((len(pos), 2))
            tri = (accessor(g, blob, p['indices']) if 'indices' in p else np.arange(len(pos))).astype(np.int64)
            mat = g['materials'][p['material']] if 'material' in p else {}
            tex = mat.get('pbrMetallicRoughness', {}).get('baseColorTexture')
            img = None
            if tex is not None:
                v = g['bufferViews'][g['images'][g['textures'][tex['index']]['source']]['bufferView']]
                img = blob[v.get('byteOffset', 0):v.get('byteOffset', 0) + v['byteLength']]
            key = hashlib.sha1(img).hexdigest() if img else 'none:' + mat.get('name', '')
            groups.setdefault(key, (mat.get('name', ''), img, []))[2].append((pos, nrm, uv, tri[:len(tri) // 3 * 3].reshape(-1, 3)))
    out = []
    for name, img, ps in groups.values():
        base = np.cumsum([0] + [len(p[0]) for p in ps[:-1]])
        out.append((name, img, np.concatenate([p[0] for p in ps]), np.concatenate([p[1] for p in ps]),
                    np.concatenate([p[2] for p in ps]), np.concatenate([p[3] + b for p, b in zip(ps, base)])))
    return out


def split_big(pos, nrm, uv, tris, limit=40000):
    """Pieces of at most `limit` triangles/vertices (index buffers count in 16 bits)."""
    out = []
    order = np.argsort(pos[tris].mean(1)[:, 0], kind='stable')
    for at in range(0, len(order), limit // 2):
        t = tris[order[at:at + limit // 2]]
        used, inv = np.unique(t, return_inverse=True)
        out.append((pos[used], nrm[used], uv[used], inv.reshape(-1, 3)))
    return out


# ---- write ----------------------------------------------------------------------------------------

def build(donor, parts, plain, dw, zdr):
    """parts: [(texture (key, name hash), NMesh)], at most len(donor.slots). -> .zdr bytes.
    plain: dict(consts=bytes, spec=(key, hash), bump=(key, hash), detail=(key, hash))"""
    solid, cut = iter(donor.slots), iter(donor.cuts)
    use = [(next(cut if isinstance(t, dict) and t.get('cut') else solid), m) for t, m in parts]
    data = dw.transplant(donor.data, donor.sys_size | DRAWABLE_SYS_NIBBLE,
                         len(donor.data) - donor.sys_size | DRAWABLE_GFX_NIBBLE, [use], donor.slots[0], None)
    ss = struct.unpack_from('<I', data, 8)[0] & 0x7FFFFFF0
    r = zdr.Resource(data[16:], ss)
    d = zdr.Drawable(r)
    sl = r.sp(d.group + 16)
    for (shader, _), (tex, _) in zip(use, parts):
        sa = r.sp(sl + shader * 8)
        t = dw.texture_records(r, sa)
        if shader in donor.tinted:                      # no picture there, as most stock materials have it
            info, tl = r.sp(sa + 32), r.sp(sa + 16)
            for p in range(r.sys[info + 4]):
                name, w = struct.unpack_from('<2I', r.sys, info + 8 + p * 8)
                if name == TINT and w & 3 == 0:
                    struct.pack_into('<Q', r.sys, tl + (w >> 2 & 255) * 8, 0)
        if not isinstance(tex, dict):                   # a dict names all four pictures itself
            tex = dict(dif=tex, spec=plain['spec'], bump=plain['bump'], detail=plain['detail'])
        for slot, (key, h) in ((DIFFUSE, tex['dif']), (SPECULAR, tex['spec']), (BUMP, tex['bump']), (DETAIL, tex['detail'])):
            struct.pack_into('<I', r.sys, t[slot] - 8, h)
            struct.pack_into('<Q', r.sys, t[slot] + 8, key)
        c = r.sp(sa + 8) + CONST_AT
        r.sys[c:c + CONST_LEN] = tex.get('consts') or plain['consts']
    return bytes(data[:16]) + bytes(r.sys) + bytes(r.gfx)

"""Puts the roads of the countryside into the far pieces, so that they do not turn to sand where the near pieces end.

The far pieces (lsh_...) were made by skyline() in ls_buildings.py, which takes only what stands more than half a metre above the land:
bridges and houses, but no road that lies on it. Here the hard surfaces of the near pieces (lse_...) of the same cell go into slots of the far
piece that are empty, with the material the near piece has now. No file and no object is added.

A surface is taken by the old picture's name (the record tells it for each part): roads, railway beds, and large paved places that lie on the land.
Left out: layers with holes (markings), small patches, what lies under the land, and what the far pieces already show in that place.
Where two taken surfaces lie closer than a hand, the lower one goes: far away they would flicker.

usage: ls_far_roads.py <settings.json> <types.ztyp> <out folder> [write] [cells like m32_m54, ...]
settings: pieces, keep_in (the near pieces as the record knows them), matches (that record), list (the loader's list with both), heights (.npz: z, x0, y0),
vise, jobs, and if wanted far_from (a folder with the far pieces as they were before; else they come from pieces). The finished pieces are only read. The out folder gets stream/ (changed far pieces, and the types), the list and the record.
Starts from far pieces without roads: run again on its own result it finds the roads there and adds nothing."""
import collections
import itertools
import json
import os
import pickle
import re
import struct
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ls_drawn as D  # noqa: E402
import ls_facades as F  # noqa: E402
import ls_join_far as J  # noqa: E402
import ls_join_ground as K  # noqa: E402
import ls_rage9 as L  # noqa: E402
from ls_pictures import MOST, pictures  # noqa: E402

ROAD = re.compile(r'road|freeway|fwy|asphalt|tarmac|highway|railtrack|runway|taxiway|parking')
NO_ROAD = re.compile(r'dirt|barrier|edge|sign|bank|line|mark|crack|overlay|stripe|cut|wall|crap|stain|rubble|vineyard|_s?lod')
PAVED = re.compile(r'concrete|sidewalk|pavement|paving|slab|ground_brick|cobble|rsn_(mc|ns|dh)_ground|drainbase|drain_?base')
NO_PAVED = re.compile(r'wall|roof|barrier|prop_|panel|stair|step|ceil|floor|dirt|pillar|_s?lod|trim|edge')
SMALL = dict(road=12.0, paved=150.0)            # square metres of one patch below which it is not worth a triangle
FLAT = .6                                       # how far a surface may lean
DEEP = .05                                      # metres under the land from where nothing is seen of it
ON = 1.5                                        # a paved place lies at most this far above the land; higher ones are floors and roofs
SAME = .3                                       # metres up or down in which a far surface counts as the same one
CLOSE = .12                                     # two taken surfaces nearer than this flicker
SLOTS = L.DIFFUSE, L.SPECULAR, L.BUMP, L.DETAIL
NEAR, FAR = re.compile(r'lse_(m?\d+_m?\d+)_\d+'), re.compile(r'lsh_(m?\d+_m?\d+)_\d+')
WORN = {}                                       # native picture: what it was put on, by the record
IN = np.array([(1 / 3, 1 / 3, 1 / 3), (.8, .1, .1), (.1, .8, .1), (.1, .1, .8)])


def kind_of(name):
    """road, paved or nothing, by the name of the old picture"""
    if ROAD.search(name) and not NO_ROAD.search(name):
        return 'road'
    return 'paved' if PAVED.search(name) and not NO_PAVED.search(name) else None


def kind_of_part(names):
    """what most of a part is, given the area of each old picture in it"""
    sums = collections.Counter()
    for (_, name), area in names.items():
        sums[kind_of(name)] += area
    kind, area = sums.most_common(1)[0] if sums else (None, 0)
    return kind if area > .5 * sum(sums.values()) else None


# ---- surfaces

def heights(T, p, step=8.0):
    """for every point all surfaces over and under it: (number of the point, number of the triangle, height)"""
    none = np.zeros(0, int), np.zeros(0, int), np.zeros(0)
    if not len(T) or not len(p):
        return none
    lo, hi = np.floor(T[:, :, :2].min(1) / step).astype(np.int64), np.floor(T[:, :, :2].max(1) / step).astype(np.int64)
    wide = hi - lo + 1
    n = wide.prod(1)
    of = np.repeat(np.arange(len(T)), n)
    i = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
    key = (lo[of, 0] + i % wide[of, 0]) * 1000003 + lo[of, 1] + i // wide[of, 0]
    order = np.argsort(key, kind='stable')
    key, of = key[order], of[order]
    c = np.floor(p[:, :2] / step).astype(np.int64)
    q = c[:, 0] * 1000003 + c[:, 1]
    a, b = np.searchsorted(key, q), np.searchsorted(key, q, 'right')
    n = b - a
    who = np.repeat(np.arange(len(p)), n)
    tri = of[np.repeat(a - (np.cumsum(n) - n), n) + np.arange(n.sum())]
    t = T[tri]
    u, v, w = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0], p[who, :2] - t[:, 0, :2]
    d = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    with np.errstate(divide='ignore', invalid='ignore'):
        e, f = (w[:, 0] * v[:, 1] - w[:, 1] * v[:, 0]) / d, (u[:, 0] * w[:, 1] - u[:, 1] * w[:, 0]) / d
        ok = (np.abs(d) > 1e-9) & (e >= -1e-6) & (f >= -1e-6) & (e + f <= 1 + 1e-6)
        z = t[:, 0, 2] + e * u[:, 2] + f * v[:, 2]
    return who[ok], tri[ok], z[ok]


def samples(t):
    """four points inside every triangle"""
    return np.einsum('sk,tkc->tsc', IN, t).reshape(-1, 3)


def shown_already(t, far):
    """triangles that have a far surface close above or below nearly everywhere"""
    p = samples(t)
    who, _, z = heights(far, p)
    hit = np.zeros(len(p), bool)
    hit[who[np.abs(z - p[who, 2]) < SAME]] = True
    return hit.reshape(-1, len(IN)).sum(1) >= 3


def covered(t, close=None):
    """triangles that lie just below others of the same lot nearly everywhere; of two in one place the first stays"""
    p = samples(t)
    who, tri, z = heights(t, p)
    own, dz = who // len(IN), z - p[who, 2]
    over = (dz < (close or CLOSE)) & ((dz > .002) | (np.abs(dz) <= .002) & (tri < own))
    hit = np.zeros(len(p), bool)
    hit[who[over]] = True
    return hit.reshape(-1, len(IN)).sum(1) >= 3


def lying_on(t, close=None):
    """triangles that lie just above others of the same lot everywhere: patches on a road, which would flicker from far away"""
    p = samples(t)
    who, tri, z = heights(t, p)
    own, dz = who // len(IN), p[who, 2] - z
    under = (dz < (close or CLOSE)) & ((dz > .002) | (np.abs(dz) <= .002) & (tri < own))
    hit = np.zeros(len(p), bool)
    hit[who[under]] = True
    return hit.reshape(-1, len(IN)).all(1)


def patches(t):
    """which triangles hang together by their corners"""
    _, v = np.unique(np.round(t.reshape(-1, 3) * 20).astype(np.int64), axis=0, return_inverse=True)
    v = v.reshape(-1, 3)
    mark = np.arange(v.max(initial=-1) + 1)
    while True:
        low = mark[v].min(1)
        new = mark.copy()
        for k in range(3):
            np.minimum.at(new, v[:, k], low)
        new = new[new]
        if np.array_equal(new, mark):
            return mark[v[:, 0]]
        mark = new


def area_of(t):
    return np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) / 2


def land(p):
    z, x0, y0 = LAND
    x, y = np.clip(p[..., 0] - x0, 0, z.shape[1] - 1.001), np.clip(p[..., 1] - y0, 0, z.shape[0] - 1.001)
    i, j = x.astype(int), y.astype(int)
    u, v = x - i, y - j
    return (z[j, i] * (1 - u) + z[j, i + 1] * u) * (1 - v) + (z[j + 1, i] * (1 - u) + z[j + 1, i + 1] * u) * v


# ---- files

def only_model(raw, name):
    r = J.resource_of(raw)
    at = next(iter(J.roots(r).values())) if name.endswith('.zdd') else 0
    d, m = J.drawable(r, at)
    return r, d, m


def count(r, g):
    return J.u32(r.sys, g.desc + 8) >> 16


def look(r, d, m, i):
    """(numbers, {slot: (picture, its short name)}) of what a part is drawn with"""
    h = r.sp(r.sp(d.group + 16) + 8 * m.shaders[i])
    rec = J.DW.texture_records(r, h)
    c = r.sp(h + 8) + L.CONST_AT
    return bytes(r.sys[c:c + L.CONST_LEN]), tuple((k, None if rec.get(k) is None else (struct.unpack_from('<Q', r.sys, rec[k] + 8)[0], J.u32(r.sys, rec[k] - 8))) for k in SLOTS)


def tint(r, h):
    """the places in the picture list of the material at h that hold a table of tints"""
    info, table = r.sp(h + 32), r.sp(h + 16)
    words = (struct.unpack_from('<2I', r.sys, info + 8 + 8 * k) for k in range(r.sys[info + 4]))
    return [at for at in (table + 8 * (w >> 2 & 255) for name, w in words if name == L.TINT and w & 3 == 0) if r.sp(at) is not None]


def untinted(r, h):
    """takes the table of tints from a material. A corner's colour picks a row of it, and the colour here is the empty slot's old one:
    in some slots that row is all but black. Without a table, as in most materials, the picture shows as it is."""
    for at in tint(r, h):
        struct.pack_into('<Q', r.sys, at, 0)


def solid(r, d, m, i):
    """a wall material without holes, in a part with the usual layout"""
    s = m.shaders[i]
    h = r.sp(r.sp(d.group + 16) + 8 * s)
    return d.shader_names[s] == L.BUILDING_SHADER and r.sys[h + 0x39] == 0 and tuple((a, e) for a, _, _, e in m.geometries[i].slots) == L.PLAIN_LAYOUT


def read(path):
    with open(path, 'rb') as f:
        return f.read()


def names_of(f, raw):
    """{part: {old picture: area}}; the record fits the piece as it is now, or as it was kept"""
    rows = FILES[f][0][1]
    for b in (raw, read(f'{A["keep_in"]}/{f}') if os.path.exists(f'{A["keep_in"]}/{f}') else None):
        if b is not None:
            r, d, m = only_model(b, f)
            had = [i for i, g in enumerate(m.geometries) if count(r, g) > 1]
            if len(had) == len(rows):
                return dict(zip(had, (w[1] for w in rows)))
    r, d, m = only_model(raw, f)                    # it fits neither: what its native pictures were made of elsewhere
    return {i: known_for(look(r, d, m, i)[1][0][1]) for i, g in enumerate(m.geometries) if count(r, g) > 1 and solid(r, d, m, i)}


def known_for(picture):
    """{old picture: area} of all parts that wear a native picture"""
    if not WORN:
        for (_, rows), *_ in FILES.values():
            for w in rows:
                WORN.setdefault(w[0], collections.Counter()).update(w[1])
    return WORN.get(picture and picture[0], {})


def near_surfaces(cell):
    """[(kind, look, corners, normals, coordinates)] of the hard surfaces of a cell, and the files that could not be read"""
    out, odd = [], []
    for p in CELLS['near'].get(cell, ()):
        f = next(n for n in (p['name'] + e for e in ('.zdr', '.zdd')) if os.path.exists(f'{A["pieces"]}/{n}'))
        raw = read(f'{A["pieces"]}/{f}')
        names = names_of(f, raw) if f in FILES else {}
        odd += [] if f in FILES else [f]
        r, d, m = only_model(raw, f)
        for i, w in names.items():
            kind = kind_of_part(w)
            if kind is None or count(r, m.geometries[i]) < 2 or not solid(r, d, m, i):
                continue
            g = m.geometries[i]
            q, n, uv = F.vertices(r, g)
            t = D.corners(bytes(r.gfx[g.ib.data:g.ib.data + g.ib.count * g.ib.stride]))
            out.append((kind, look(r, d, m, i), (q + (p['x'], p['y'], p['z']))[t], n[t], uv[t]))
    return out, odd


def far_path(name):
    at = f'{A["far_from"]}/{name}.zdd' if A.get('far_from') else ''
    return at if at and os.path.exists(at) else f'{A["pieces"]}/{name}.zdd'


def far_tris(cells):
    out = [np.zeros((0, 3, 3))]
    for cell in cells:
        for p in CELLS['far'].get(cell, ()):
            r, d, m = only_model(read(far_path(p['name'])), '.zdd')
            for g in m.geometries:
                if count(r, g) > 1:
                    t = D.corners(bytes(r.gfx[g.ib.data:g.ib.data + g.ib.count * g.ib.stride]))
                    out.append((D.positions(r.gfx, g.vb.data, D._vertices(g), g.slots[0][1]) + (p['x'], p['y'], p['z']))[t])
    return np.concatenate(out)


def around(cell):
    i, k = (int(v.replace('m', '-')) for v in cell.split('_'))
    return [f'{a:02d}_{b:02d}'.replace('-', 'm') for a in range(i - 1, i + 2) for b in range(k - 1, k + 2)]


def two(*corners):
    """a lone triangle as two halves: a part with only one triangle counts as empty everywhere"""
    if len(corners[0]) != 1:
        return corners
    return tuple(np.stack([np.stack([x[0, 0], x[0, 1], (x[0, 1] + x[0, 2]) / 2]), np.stack([x[0, 0], (x[0, 1] + x[0, 2]) / 2, x[0, 2]])]) for x in corners)


def chosen(cell):
    """the surfaces of a cell that the far pieces lack: ([(look, corners, normals, coordinates)], numbers, odd files)"""
    parts, odd = near_surfaces(cell)
    tally = collections.Counter()
    if not parts:
        return [], tally, odd
    look_, kind = np.repeat(np.arange(len(parts)), [len(p[2]) for p in parts]), np.repeat([p[0] == 'road' for p in parts], [len(p[2]) for p in parts])
    t, n, uv = (np.concatenate([p[k] for p in parts]) for k in (2, 3, 4))
    c = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    a = area_of(t)
    ok = (a > 1e-4) & (np.abs(c[:, 2]) > FLAT * 2 * a)
    up = t[:, :, 2] - land(t)
    ok &= kind | (np.abs(up).max(1) < ON)

    def keep(mask, why):
        nonlocal look_, kind, t, n, uv, a, up
        tally[why] += a[~mask].sum()
        look_, kind, t, n, uv, a, up = (x[mask] for x in (look_, kind, t, n, uv, a, up))
    keep(ok, 'steep, or a floor above the land')
    tally['road there'], tally['paved there'] = a[kind].sum(), a[~kind].sum()
    keep(~(samples(t)[:, 2] < land(samples(t)) - DEEP).reshape(-1, len(IN)).all(1), 'under the land')
    far = far_tris(around(cell))
    keep(~shown_already(t, far), 'far already')
    size = patches(t) if len(t) else np.zeros(0, int)
    size = np.bincount(size, a)[size] if len(t) else a
    keep(size > np.where(kind, SMALL['road'], SMALL['paved']), 'small patches')
    keep(~covered(t), 'under another one')
    keep(~lying_on(t), 'patches on another one')
    tally['road taken'], tally['paved taken'], tally['triangles'] = a[kind].sum(), a[~kind].sum(), len(t)
    sets = collections.defaultdict(list)
    for i in np.unique(look_):
        s = look_ == i
        sets[parts[i][1]].append((t[s], n[s], uv[s]))
    return [(k, *two(*(np.concatenate([x[j] for x in v]) for j in range(3)))) for k, v in sets.items()], tally, odd


class Writer:
    """the usual writer, for parts that reach farther than its clusters count"""

    def __getattr__(self, name):
        return getattr(J.DW, name)

    def index_buffer(self, mesh):
        mid = np.round((mesh.p.min(0) + mesh.p.max(0)) / 2)
        ib, n, tris, refs = J.DW.index_buffer(L.NMesh(mesh.p - mid, mesh.n, mesh.t, np.array(mesh.tris)))
        table = K.shifted(np.frombuffer(ib, '<u4', 4 * n, 12).reshape(-1, 4), mid)
        return ib[:12] + table.tobytes() + ib[12 + 16 * n:], n, tris, refs


def copied(r, at, size, links=None):
    """a block of the file's first part once more at its end; links: {place in it: where it leads now}"""
    r.sys.extend(bytes(-len(r.sys) % 16))
    to = len(r.sys)
    r.sys.extend(r.sys[at:at + size])
    for o, v in (links or {}).items():
        struct.pack_into('<Q', r.sys, to + o, J.S0 + v)
    return to


def new_material(r, h):
    """a material like the one at h, with numbers and picture records of its own"""
    c, table = r.sp(h + 8), r.sp(h + 16)
    size, n = struct.unpack_from('<H', r.sys, h + 0x3A)[0], r.sys[r.sp(h + 32) + 1]
    if r.sp(c) != c + 8 or not c < table <= c + size - 8 * n:       # the list of pictures lies behind the numbers, in the same block
        raise ValueError('an unknown kind of material')
    links = {}
    for k in range(n):
        x = r.sp(table + 8 * k)
        if x is not None:
            z = r.sp(x + 48)
            z = copied(r, z - 16, 32, {16: r.sp(z)}) + 16
            links[table - c + 8 * k] = copied(r, x, 80, {48: z})
    new = copied(r, c, size, links)
    struct.pack_into('<Q', r.sys, new, J.S0 + new + 8)
    return copied(r, h, 64, {8: new, 16: new + table - c})


def new_part(r, g):
    """a part like g that draws nothing yet, with lists of its own"""
    mid = L.NMesh(np.zeros((3, 3)), np.tile([0., 0, 1], (3, 1)), np.zeros((3, 2)), np.array([[0, 1, 2]]))
    shade = {s: bytes(r.gfx[g.vb.data + o:g.vb.data + o + z]) for s, o, z, e in g.slots if e == 28 and z == 4}
    vb, offsets, words = L._vertex_buffer(r.gfx[g.vb.data:g.vb.data + 128], g.slots, mid, shade)
    ib, clusters, tris, refs = J.DW.index_buffer(mid)
    form = copied(r, g.format, 0x140)
    for s, o in offsets.items():
        struct.pack_into('<I', r.sys, form + 4 * s, o)
    struct.pack_into('<I', r.sys, form + 0x138, 3 << 10 | words << 4 | g.flags & 0xF)
    out = []
    for at, size, data, links in ((g.vb_at, 80, vb, {64: form}), (g.ib_at, 64, ib, {})):
        r.gfx.extend(bytes(-len(r.gfx) % 256))
        new = copied(r, at, size, {**links, 40: copied(r, r.sp(at + 40), 32)})
        struct.pack_into('<I', r.sys, new + 8, len(data) // 4)
        struct.pack_into('<Q', r.sys, new + 24, J.G0 + len(r.gfx))
        r.gfx.extend(data)
        out.append(new)
    desc = copied(r, g.desc, 32, {0: out[1]})
    struct.pack_into('<II', r.sys, desc + 8, clusters | tris << 16, refs << 8)
    return copied(r, g.at, 80, {8: out[0], 64: desc})


def more_slots(raw, k):
    """a far piece with k more empty slots, each with a material of its own. What is in the file stays where it is."""
    r, d, m = only_model(raw, '.zdd')
    S, n, src = r.sys, len(m.geometries), next(i for i in range(len(m.geometries)) if solid(r, d, m, i))
    if n + k > J.PARTS or d.shader_count + k > J.PARTS:
        raise ValueError('too many parts')
    g, h = m.geometries[src], r.sp(r.sp(d.group + 16) + 8 * m.shaders[src])
    parts, mats = [new_part(r, g) for _ in range(k)], [new_material(r, h) for _ in range(k)]
    more = r.sp(d.at + 0xB0)
    lists = [(at, r.sp(at), n_, size) for at, n_, size in ((m.at + 8, n, 8), (m.at + 24, n + 1, 32), (m.at + 32, n, 2), (d.group + 16, d.shader_count, 8),
                                                           (more, n, 16), (more + 48, n, 4))]
    first, end = struct.unpack_from('<2H', S, r.sp(more + 48) + 4 * src)
    blocks, had = bytes(S[r.sp(more + 64) + 80 * first:r.sp(more + 64) + 80 * end]), struct.unpack_from('<H', S, more + 72)[0]
    extra = (struct.pack(f'<{k}Q', *(J.S0 + x for x in parts)), struct.pack('<8f', *[0.] * 8) * k, struct.pack(f'<{k}H', *range(d.shader_count, d.shader_count + k)),
             struct.pack(f'<{k}Q', *(J.S0 + x for x in mats)), bytes(S[r.sp(more) + 16 * src:r.sp(more) + 16 * src + 16]) * k,
             b''.join(struct.pack('<2H', had + i * (end - first), had + (i + 1) * (end - first)) for i in range(k)))
    for (at, where, count_, size), b in zip(lists + [(more + 64, r.sp(more + 64), had, 80)], extra + (blocks * k,)):
        S.extend(bytes(-len(S) % 16))
        struct.pack_into('<Q', S, at, J.S0 + len(S))
        S.extend(S[where:where + count_ * size] + b)
    n += k
    struct.pack_into('<2H', S, m.at + 16, n, n)
    struct.pack_into('<H', S, m.at + 22, n)
    S[m.at + 0x30], S[m.at + 0x35] = 2 * n >> 8, 2 * n & 255
    struct.pack_into('<H', S, m.at + 0x36, n)
    struct.pack_into('<2H', S, d.group + 24, d.shader_count + k, d.shader_count + k)
    struct.pack_into('<H', S, r.sp(more + 32) + 2, n)
    for o, c in ((0, 4 * n), (48, n), (64, had + k * (end - first))):
        struct.pack_into('<2H', S, more + o + 8, c, c)
    pages = r.sp(8)
    S[pages + 8], S[pages + 9] = 1 if len(S) <= 65536 else 2, 1 if len(r.gfx) <= 65536 else 2
    return J.packed(S, r.gfx)


def empty_slots(raw):
    r, d, m = only_model(raw, '.zdd')
    return [i for i, g in enumerate(m.geometries) if count(r, g) < 2 and solid(r, d, m, i) and m.shaders.count(m.shaders[i]) == 1
            and all(v for _, v in look(r, d, m, i)[1])]


def with_parts(raw, place, sets):
    """a far piece with more in it: [(look, corners in the map, normals, coordinates)] in its empty slots. -> file, slots, (lo, hi) of the model"""
    r, d, m = only_model(raw, '.zdd')
    empty = empty_slots(raw)
    new, used = {}, []
    shaders = r.sp(d.group + 16)
    lists = [(b.data, b.data + b.count * b.stride) for g in m.geometries for b in (g.vb, g.ib)]
    for (consts, shown), t, n, uv in sets:
        mesh = F.welded(((t - place).reshape(-1, 3), n.reshape(-1, 3), uv.reshape(-1, 2), np.arange(3 * len(t)).reshape(-1, 3)))
        for x in F.halves(mesh):
            if not empty:
                raise ValueError('no empty slot left')
            i = empty.pop(0)
            h = F.wear(r, shaders, m.shaders[i], dict(shown))
            untinted(r, h)
            c = r.sp(h + 8) + L.CONST_AT
            r.sys[c:c + L.CONST_LEN] = consts
            new[m.geometries[i].at] = m, i, x
            used.append(i)
    lo, hi = np.array(d.bmin), np.array(d.bmax)
    q = np.concatenate([x[2][0] for x in new.values()])
    lo2, hi2 = np.minimum(lo, q.min(0)), np.maximum(hi, q.max(0))
    old, mid = np.array(struct.unpack_from('<3f', r.sys, d.at + 32)), (lo2 + hi2) / 2      # the ball holds the old one and every new corner
    ball = max(np.linalg.norm(mid - old) + d.radius, np.linalg.norm(q - mid, axis=1).max()) + .01
    struct.pack_into('<3ff3f', r.sys, d.at + 32, *mid, min(ball, np.linalg.norm(hi2 - mid) + .01), *lo2)
    struct.pack_into('<3f', r.sys, d.at + 64, *hi2)
    if len(pictures(raw[:16] + bytes(r.sys))) > MOST:
        F.fewer_pictures(r, d.at, new)
    mask = J.u32(r.sys, d.at + 0x80) & 0xFF         # the passes of a model are those of all its materials: an empty slot counts too
    if not mask & 1:
        raise ValueError('the piece is not drawn in the usual pass')
    data = F.laid_again(raw, r, new, lists)
    return data, used, (lo2.tolist(), hi2.tolist())


def read_back(raw, new, place, sets):
    """the farthest a corner lies from where the near piece has it (m); stops if anything else of the file changed"""
    (a, da, ma), (b, db, mb) = only_model(raw, '.zdd'), only_model(new, '.zdd')
    rest, far = collections.defaultdict(list), 0.
    for i, (g, h) in enumerate(itertools.zip_longest(ma.geometries, mb.geometries)):
        t = D.corners(bytes(b.gfx[h.ib.data:h.ib.data + h.ib.count * h.ib.stride]))
        p = D.positions(b.gfx, h.vb.data, D._vertices(h), h.slots[0][1])
        mid, reach, _ = K.clusters(K.table_of(b, h))
        whose = np.repeat(np.arange(len(mid)), (K.table_of(b, h)[:, 0] >> 7 & 127) + 1)
        if (np.linalg.norm(p[t] - mid[whose][:, None], axis=2).max(1) > reach[whose] + 2e-3).any():
            raise ValueError('a triangle lies outside its cluster')
        if len(t) > 1:
            if (p[t].min((0, 1)) < np.array(db.bmin) - 5e-3).any() or (p[t].max((0, 1)) > np.array(db.bmax) + 5e-3).any():
                raise ValueError('a part leaves the box of the model')
            if np.linalg.norm(p[t] - struct.unpack_from('<3f', b.sys, db.at + 32), axis=2).max() > db.radius + .02:
                raise ValueError('a part leaves the ball of the model')
        if g is not None and count(a, g) > 1:
            same = lambda r, g: bytes(r.gfx[g.vb.data:g.vb.data + 4 * g.vb.count]) + bytes(r.gfx[g.ib.data:g.ib.data + g.ib.count * g.ib.stride])
            if same(a, g) != same(b, h) or look(a, da, ma, i) != look(b, db, mb, i):
                raise ValueError('an old part is not what it was')
        elif len(t) > 1:
            if tint(b, b.sp(b.sp(db.group + 16) + 8 * mb.shaders[i])):
                raise ValueError('a new part takes its colour from a table of tints')
            rest[look(b, db, mb, i)].append(p[t] + place)
    want = collections.defaultdict(list)
    for s in sets:
        want[s[0]].append(s[1])
    if set(want) != set(rest):
        raise ValueError('a material is not that of the near piece')
    for k, v in want.items():
        x, y = (np.concatenate(q) for q in (v, rest[k]))
        if len(x) != len(y):
            raise ValueError('triangles are missing')
        from_ = np.round(x.mean(1) * 2).astype(np.int64)
        grid = collections.defaultdict(list)
        for j, c in enumerate(np.round(y.mean(1) * 2).astype(np.int64).tolist()):
            grid[tuple(c)].append(j)
        for j, c in enumerate(from_.tolist()):
            near = [q for o in np.ndindex(3, 3, 3) for q in grid.get((c[0] + o[0] - 1, c[1] + o[1] - 1, c[2] + o[2] - 1), ())]
            turns = np.stack([y[near][:, [0, 1, 2]], y[near][:, [1, 2, 0]], y[near][:, [2, 0, 1]]], 1)
            far = max(far, float(np.abs(turns - x[j]).max((2, 3)).min()) if near else np.inf)
    return far


# ---- all of it

def start(a):
    global A, LAND, FILES, CELLS
    A = a
    J.start(a)
    F.D, F.L, F.ZDR, F.DW = D, L, J.ZDR, Writer()
    FILES = pickle.load(open(a['matches'], 'rb'))['files']
    LAND = np.load(a['tmp'] + '/heights.npy', mmap_mode='r'), *a['land_at']
    CELLS = cells_of(json.load(open(a['list']))['props'])


def cells_of(props):
    out = dict(near=collections.defaultdict(list), far=collections.defaultdict(list))
    for p in props:
        for k, form in (('near', NEAR), ('far', FAR)):
            m = form.fullmatch(p['name'])
            if m:
                out[k][m[1]].append(p)
    return out


def need(s):
    """slots that a material takes: a part holds so many corners"""
    return 1 + 3 * len(s[1]) // F.MOST


def shared_out(sets, free):
    """which file takes which material: the largest first, into the file with the most room. free: {file: empty slots}"""
    out, left = collections.defaultdict(list), []
    free = dict(free)
    for s in sorted(sets, key=lambda s: -area_of(s[1]).sum()):
        f = max(free, key=free.get)
        if free[f] < need(s):
            left.append(s)
            continue
        free[f] -= need(s)
        out[f].append(s)
    return out, left


def one(job):
    cell, out = job
    sets, tally, odd = chosen(cell)
    far = CELLS['far'].get(cell, [])
    res = dict(cell=cell, tally=tally, odd=odd, files=[], left=0., far=0., slots=0)
    if not sets:
        return res
    if not far:
        res['homeless'] = tally['road taken'], tally['paved taken']
        return res
    raws = {p['name']: read(far_path(p['name'])) for p in far}
    wide = dict(raws)
    lack = sum(need(x) for x in sets) - sum(len(empty_slots(b)) for b in raws.values())
    for n, raw in sorted(raws.items(), key=lambda x: len(x[1])):    # as many new slots as are missing, in the smallest file first
        if lack > 0:
            r, d, m = only_model(raw, '.zdd')
            k = min(lack + len(raws) - 1, J.PARTS - max(len(m.geometries), d.shader_count))
            wide[n], lack = more_slots(raw, k), lack - k
            res['slots'] += k
    plan, left = shared_out(sets, {n: len(empty_slots(b)) for n, b in wide.items()})
    res['left'] = sum(area_of(s[1]).sum() for s in left)
    for p in far:
        n = p['name']
        if n not in plan:
            continue
        place = np.array([p['x'], p['y'], p['z']])
        new, used, (lo, hi) = with_parts(wide[n], place, plan[n])
        res['far'] = max(res['far'], read_back(raws[n], new, place, plan[n]))
        res['files'].append((n, used, lo, hi, len(raws[n]), len(new), len(pictures(new))))
        if out:
            with open(f'{out}/stream/{n}.zdd', 'wb') as f:
                f.write(new)
    return res


def main(settings, typed, out, *more):
    only, write = [m for m in more if m != 'write'], 'write' in more
    a = json.load(open(settings))
    q = np.load(a['heights'])
    a['land_at'] = [int(q['x0']), int(q['y0'])]
    os.makedirs(a['tmp'], exist_ok=True)
    np.save(a['tmp'] + '/heights.npy', q['z'])
    if write:
        os.makedirs(out + '/stream', exist_ok=True)
    whole = json.load(open(a['list']))
    cells = [c for c in sorted(cells_of(whole['props'])['near']) if not only or c in only]
    start(a)
    with ProcessPoolExecutor(int(a.get('jobs', 4)), initializer=start, initargs=(a,)) as ex:
        done = list(ex.map(one, [(c, out if write else None) for c in cells], chunksize=4))
    total = sum((d['tally'] for d in done), collections.Counter())
    for k, v in total.items():
        print(f'{v:12.0f} {"" if k == "triangles" else "m2 "}{k}')
    made = {f[0]: f for d in done for f in d['files']}
    print(len(cells), 'cells,', len(made), 'far pieces changed;', sum(f[4] for f in made.values()) >> 20, 'MB before,', sum(f[5] for f in made.values()) >> 20, 'after, largest', max((f[5] for f in made.values()), default=0) >> 10,
          'KB; slots added', sum(d['slots'] for d in done), '; most pictures', max((f[6] for f in made.values()), default=0), '; farthest a corner is off', round(max(d['far'] for d in done), 5), 'm;', 'written' if write else 'nothing written')
    print('no room for', [(d['cell'], round(d['left'])) for d in done if d['left'] > 1], '\nno far piece', [(d['cell'], round(sum(d['homeless']))) for d in done if 'homeless' in d], '\nnot read', [f for d in done for f in d['odd']])
    if write:
        save(a, whole, typed, out, made)
    return done


def save(a, whole, typed, out, made):
    import map_types
    import rhash
    props = [dict(p, low=round(made[p['name']][2][2], 4)) if p['name'] in made and 'low' in p and made[p['name']][2][2] < p['low'] - 1e-3 else p for p in whole['props']]
    with open(f'{out}/{os.path.basename(a["list"])}', 'w') as f:
        json.dump(dict(whole, props=props), f, indent=1)
    kinds, had, have = J.types(read(typed), map_types, rhash.mm3_64, {n: f[2:4] for n, f in made.items()}, set())
    assert had == have
    with open(f'{out}/stream/{os.path.basename(typed)}', 'wb') as f:
        f.write(kinds)
    known = pickle.load(open(a['matches'], 'rb'))
    for n, used, *_ in made.values():               # the record has a row for every part with something in it
        r, d, m = only_model(read(f'{out}/stream/{n}.zdd'), '.zdd')
        full = [i for i, g in enumerate(m.geometries) if count(r, g) > 1]
        (place, rows), old = known['files'][n + '.zdd'][0], iter(known['files'][n + '.zdd'][0][1])
        if len(rows) != len(full) - len(used):
            raise ValueError(f'{n}: the record does not fit')
        known['files'][n + '.zdd'] = [(place, [(look(r, d, m, i)[1][0][1][0], {}, 0.) if i in used else next(old) for i in full])]
    with open(f'{out}/{os.path.basename(a["matches"])}', 'wb') as f:
        pickle.dump(known, f)


if __name__ == '__main__':
    main(*sys.argv[1:])

"""Gives the vine rows of the vineyard their leaves back, with the newer game's own grape vine.

The first conversion dropped every material with "leaf" in its name, so stems, posts and wires stood bare. The newer game has a grape
vine on a wire of the same height (veg_tree_muscadine_*). Its leaves and grapes are laid along every stretch where the old map had
leaves, at the old height and down the same slope; stems and posts stay the ones that stand there. The rows are cut into blocks. Each
block has a near version, with the leaves of the plant's own coarsest close-up shape, and a far one, with the cards that the game itself
shows from afar. The loader hides a far version (lsy_) while the near one of the same name (lsx_) stands.

usage: ls_vines.py <settings.json of ls_soft_ground.py> <original vine models> <native vine models> <donors> <out folder> [write]
original: the .ydr of all *vines_*, *vineslmb*, *vinegrapes_*; native: the .#ft and _batchLod.#dr of veg_tree_muscadine_*;
donors: the stock buildings that ls_rage9.py uses, with plain_consts.bin. Writes .zdd, .ztyp and the list; installs nothing."""
import collections
import glob
import hashlib
import json
import os
import re
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
LEAF = re.compile(r'grapevineleaf')
KINDS = 'lrg_02', 'lrg_03', 'lrg_05'            # three of the plant's shapes: green, green with many grapes, and turning yellow
TURN = 0, 1, 0, 2, 1, 0, 2, 0                   # how often each comes: the old rows were mostly green
WIRE = 0xbebdc2973a5ca384                       # the picture of the plant's own wire: the old one is still there
LONG = 5.9                                      # metres of row that one plant covers
MIDDLE = 1.66                                   # metres over the foot of a stem where the old leaves had their middle
LINK = .3, 2                                    # metres of a square, and squares between leaves of one stretch: rows stand over four metres apart
BLOCK = 60                                      # metres
NEAR, FAR = 85.0, 420.0                         # metres from a block's middle
FILES = 5                                       # for the near blocks; the far ones share one more
MOST = 40000                                    # points of one part, both sides of the leaves together
NUMBERS = {3: .6, 27: .35, 29: 1, 40: 1, 41: 1, 42: 1, 46: 24, 47: 24}         # of the cut-out material, as the low plants of the map have it
DETAIL = 0x59932052CC65CBEE, 0xB2307B84         # no detail picture
S0, G0 = 0x50000000, 0x60000000


# ---- the old rows

def samples(tris, n=6):
    """points spread over each triangle"""
    g = np.array([(a, b, n - a - b) for a in range(n + 1) for b in range(n + 1 - a)]) / n
    return np.einsum('sk,tkc->tsc', g, tris).reshape(-1, 3)


def stretches(p):
    """the number of the stretch of row that each point belongs to"""
    size, reach = LINK
    u, inv = np.unique(np.floor(p[:, :2] / size).astype(int), axis=0, return_inverse=True)
    at, label, n = {tuple(v): i for i, v in enumerate(u.tolist())}, np.full(len(u), -1), 0
    for i in range(len(u)):
        if label[i] >= 0:
            continue
        label[i], todo = n, [i]
        while todo:
            a, b = u[todo.pop()].tolist()
            for c in range(a - reach, a + reach + 1):
                for d in range(b - reach, b + reach + 1):
                    j = at.get((c, d))
                    if j is not None and label[j] < 0:
                        label[j] = n
                        todo.append(j)
        n += 1
    return label[inv.reshape(-1)]


def line(p, step=1.0):
    """the middle of one stretch of leaves: (places along it, their x y z)"""
    c = p[:, :2].mean(0)
    d = np.linalg.eigh(np.cov((p[:, :2] - c).T))[1][:, 1]
    d = d if (d[0], d[1]) > (0, 0) else -d                     # the same way round wherever it is worked out
    s = (p[:, :2] - c) @ d
    lo, hi = s.min(), s.max()
    n = max(2, int(round((hi - lo) / step)) + 1)
    at = np.linspace(lo, hi, n)
    side, high = (p[:, :2] - c) @ [-d[1], d[0]], p[:, 2]
    rows = []
    for a in at:
        for wide in (step, 2 * step, 1e9):
            on = np.abs(s - a) <= wide
            if on.sum() >= 12:
                break
        u = s[on] - s[on].mean()                               # a slope must not pull the ends towards the middle
        fall = (u * high[on]).sum() / max((u * u).sum(), 1e-9) if np.ptp(u) > .5 else 0
        z = high[on] - u * fall
        rows.append((np.percentile(side[on], [5, 95]).mean(), np.percentile(z, [5, 95]).mean() + (a - s[on].mean()) * fall))
    q = np.array(rows)
    if n > 4:                                                  # single leaves that stick out do not bend the row
        pad = np.r_[q[:1] * 2 - q[1:3][::-1], q, q[-1:] * 2 - q[-3:-1][::-1]]
        q = sum(w * pad[k:k + n] for k, w in enumerate((.1, .2, .4, .2, .1)))
    return at - lo, np.c_[c + at[:, None] * d + q[:, :1] * [-d[1], d[0]], q[:, 1]]


def pick(*what):
    """a number that is the same at every run"""
    return int.from_bytes(hashlib.sha1(repr(what).encode()).digest()[:6], 'big')


def plants(long, key, each=LONG):
    """[(shape, where it begins, turned round)] along a stretch; the last one may reach over its end"""
    start = -(pick(key, 'start') % 1000) / 1000 * each
    n = int(np.ceil((long - start) / each))
    return [(TURN[pick(key, i) % len(TURN)], start + i * each, bool(pick(key, i, 'turn') % 2)) for i in range(n)]


# ---- the plant

def drawable(ZDR, raw):
    """(resource, model) of a file as the game has it; in a .#ft the model lies inside, and no file says where its second part begins"""
    r = ZDR.Resource(raw, len(raw))
    r.gfx = bytearray(len(raw))                                # until the cut is known every place will do
    for at in (0, r.sp(0x18)):
        try:
            parts = [g for lod in ZDR.Drawable(r, at).lods if lod for m in lod for g in m.geometries]
        except Exception:                                      # no model begins here
            continue
        if not parts or any(g.ib.data is None or g.vb.data is None for g in parts):
            continue
        end = max(g.ib.data + g.ib.count * g.ib.stride for g in parts)
        for cut in range((len(raw) - end) // 16 * 16, 0, -16):
            if all(ZDR.u32(raw, cut + g.ib.data) >> 30 == 2 and ZDR.u32(raw, cut + g.ib.data + 4) == ZDR.u32(raw, g.desc + 8) >> 16 for g in parts):
                r = ZDR.Resource(raw, cut)
                return r, ZDR.Drawable(r, at)
    raise ValueError('no model found')


def facing(v):
    """the game's packed directions as vectors"""
    x, y = ((v >> s & 1023) / 1023 * 2 - 1 for s in (0, 10))
    z = 1 - np.abs(x) - np.abs(y)
    t = np.maximum(-z, 0)
    n = np.stack([x - np.where(x >= 0, t, -t), y - np.where(y >= 0, t, -t), z], 1)
    return n / np.linalg.norm(n, axis=1, keepdims=True)


def positions(gfx, at, count, offset):
    """the corners of a list of points: two axes with 24 bits, one with 16; a word in its head tells which (plants have y as the short one)"""
    v = np.frombuffer(gfx, '<u8', count, at + offset).astype(np.int64)
    lo, scale = np.frombuffer(gfx, '<f4', 3, at + 96), np.frombuffer(gfx, '<f4', 3, at + 112)
    stored = np.stack([v >> 8 & 0xFFFFFF, v & 0xFF | (v >> 32 & 0xFFFF) << 8, v >> 48 & 0xFFFF], 1) * scale.astype(float) + lo
    return stored[:, np.argsort({0: (2, 1, 0), 1: (2, 0, 1), 2: (0, 1, 2)}[struct.unpack_from('<I', gfx, at + 108)[0]])]


def cards(tris, pos):
    """the number of the leaf card that each triangle belongs to: triangles that share a corner"""
    _, at = np.unique(np.rint(pos / .002).astype(np.int64), axis=0, return_inverse=True)
    t = at.reshape(-1)[tris]
    of = np.arange(t.max() + 1)
    while True:
        m = of[t].min(1)
        new = of.copy()
        np.minimum.at(new, t.reshape(-1), np.repeat(m, 3))
        new = new[new]
        if (new == of).all():
            return np.unique(of[t[:, 0]], return_inverse=True)[1].reshape(-1)
        of = new


def shape(DW, ZDR, D, raw, lod):
    """[(pictures, points, directions, places in the picture, triangles, card of each)] of the plant's leaves and grapes, without post, stem and wire"""
    r, d = drawable(ZDR, raw)
    shaders, out = r.sp(d.group + 16), []
    for m in [v for v in d.lods if v][lod]:
        for g, s in zip(m.geometries, m.shaders):
            at = r.sp(shaders + 8 * s)
            rec = {k: (ZDR.u64(r.sys, v + 8), ZDR.u32(r.sys, v - 8)) for k, v in DW.texture_records(r, at).items() if v is not None}
            if r.sys[at + 0x39] & 3 != 3 or rec[0xC8E8C282][0] == WIRE:          # 3: a cut-out surface
                continue
            slots = {k: (o, e) for k, o, _, e in g.slots}
            n, gfx, base = D._vertices(g), bytes(r.gfx), g.vb.data
            pos = positions(gfx, base, n, slots[0][0])
            o, e = slots[28]
            uv = np.frombuffer(gfx, '<f4', 2 * n, base + o).reshape(-1, 2) if e == 16 else np.frombuffer(gfx, '<i2', 2 * n, base + o).reshape(-1, 2) / 32767 * (struct.unpack_from('<f', gfx, base + 124)[0] or 4.0)
            nrm = facing(np.frombuffer(gfx, '<u4', n, base + slots[4][0]).astype(np.int64))
            t = D.corners(gfx[g.ib.data:g.ib.data + g.ib.count * g.ib.stride])
            t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]
            if not len(t):
                continue
            c = cards(t, pos)
            low = np.full(c.max() + 1, np.inf)
            np.minimum.at(low, c, pos[t][:, :, 2].min(1))
            keep = low[c] > .2                                 # what reaches the ground is post or stem
            out.append((dict(dif=rec[0xC8E8C282], spec=rec[0xC6F46E79], bump=rec[0x1E77BF4C]), pos, nrm, uv.astype(float), t[keep], c[keep]))
    return out


def middle(parts):
    """the height over the plant's foot with as much leaf above as below: by surface, since small leaves have as many corners as large ones"""
    t = np.concatenate([p[1][p[4]] for p in parts])
    area, z = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1), t[:, :, 2].mean(1)
    order = np.argsort(z)
    total = np.cumsum(area[order])
    return float(z[order][np.searchsorted(total, total[-1] / 2)])


def laid(parts, lift, begin, turned, along, places):
    """one plant on its stretch: [(pictures, points in the map, directions, places in the picture, triangles)]; cards past the end are left out"""
    out, long = [], along[-1]
    for pics, pos, nrm, uv, t, c in parts:
        x, y = (LONG - pos[:, 0], -pos[:, 1]) if turned else (pos[:, 0], pos[:, 1])
        nx, ny = (-nrm[:, 0], -nrm[:, 1]) if turned else (nrm[:, 0], nrm[:, 1])
        s = x + begin
        n = np.bincount(c)
        mid = np.bincount(c, s[t].mean(1)) / np.maximum(n, 1)
        keep = ((mid > 0) & (mid < long))[c]
        if not keep.any():
            continue
        used, inv = np.unique(t[keep], return_inverse=True)
        s, y, z, nx, ny, nz = s[used], y[used], pos[used, 2], nx[used], ny[used], nrm[used, 2]
        q = np.stack([np.interp(s, along, places[:, k]) for k in range(3)], 1)
        past = np.where(s < 0, s, np.where(s > long, s - long, 0))             # a card's tip may reach past the end: it goes straight on
        ends = np.stack([places[1] - places[0], places[-1] - places[-2]]) / np.array([[along[1] - along[0]], [along[-1] - along[-2]]])
        q += past[:, None] * ends[(s > long).astype(int)]
        i = np.clip(np.searchsorted(along, s) - 1, 0, len(along) - 2)
        d = (places[i + 1] - places[i])[:, :2]
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        side = np.stack([-d[:, 1], d[:, 0]], 1)
        p = np.c_[q[:, :2] + side * y[:, None], q[:, 2] + z + lift - MIDDLE]
        out.append((pics, p, np.c_[d * nx[:, None] + side * ny[:, None], nz], uv[used], inv.reshape(-1, 3)))
    return out


# ---- files

def joined(parts):
    """parts with the same pictures as one, cut where a part has too many points"""
    by = collections.OrderedDict()
    for p in parts:
        by.setdefault(p[0]['dif'][0], []).append(p)
    out = []
    for same in by.values():
        bag, n = [], 0
        for p in same + [None]:
            if bag and (p is None or n + len(p[1]) > MOST // 2):
                base = np.cumsum([0] + [len(q[1]) for q in bag[:-1]])
                out.append((bag[0][0], *(np.concatenate([q[k] for q in bag]) for k in (1, 2, 3)), np.concatenate([q[4] + b for q, b in zip(bag, base)])))
                bag, n = [], 0
            if p is not None:
                bag.append(p)
                n += len(p[1])
    return out


def two_sided(p):
    """every leaf a second time the other way round, lit like its front: leaves let light through"""
    pics, pos, nrm, uv, t = p
    f = np.cross(pos[t[:, 1]] - pos[t[:, 0]], pos[t[:, 2]] - pos[t[:, 0]])
    back = (f * nrm[t].sum(1)).sum(1) < 0
    t = np.where(back[:, None], t[:, [0, 2, 1]], t)
    return pics, np.r_[pos, pos], np.r_[nrm, nrm], np.r_[uv, uv], np.r_[t, t[:, ::-1] + len(pos)]


def light(ZDR, DW, raw, pics):
    """the same file, in which the donor's materials that draw nothing name our pictures: else the game would load hundreds of a building's"""
    head, size = raw[:16], struct.unpack_from('<I', raw, 8)[0] & 0x7FFFFFF0
    r = ZDR.Resource(raw[16:], size)
    d = ZDR.Drawable(r)
    shaders = r.sp(d.group + 16)
    kinds = {0xC8E8C282: pics['dif'], 0xC6F46E79: pics['spec'], 0x1E77BF4C: pics['bump']}
    ours = {v for p in pics['all'] for v in p}
    for i in range(d.shader_count):
        for k, at in DW.texture_records(r, r.sp(shaders + 8 * i)).items():
            if at is not None and ZDR.u64(r.sys, at + 8) not in ours:
                key, short = kinds.get(k, DETAIL)
                struct.pack_into('<I', r.sys, at - 8, short)
                struct.pack_into('<Q', r.sys, at + 8, key)
    return bytes(head) + bytes(r.sys) + bytes(r.gfx)


def model(L, DW, ZDR, donors, consts, name, parts, at):
    """one block as bytes, and its box"""
    from ls_rage9 import by_place
    meshes = []
    for pics, pos, nrm, uv, t in joined(parts):
        pics, pos, nrm, uv, t = two_sided((pics, pos - at, nrm, uv, t))
        meshes.append((dict(pics, detail=DETAIL, consts=consts, cut=True), L.NMesh(pos, nrm, uv, t[by_place(pos, t)])))
    donor = min((d for d in donors if len(d.cuts) >= len(meshes)), key=lambda d: (d.geometries, len(d.data)))
    first = meshes[0][0]
    every = [[k[w][0] for w in ('dif', 'spec', 'bump', 'detail')] for k, _ in meshes]
    raw = light(ZDR, DW, L.build(donor, meshes, dict(consts=consts), DW, ZDR), dict(first, all=every))
    p = np.concatenate([m.p for _, m in meshes])
    return raw, p.min(0).tolist(), p.max(0).tolist(), sum(len(m.tris) for _, m in meshes), len(meshes)


def together(files):
    """one drawable dictionary with the models of {name: .zdr as bytes}; every pointer moves along with its model"""
    import rhash
    from formats import resource, split
    names = sorted(files, key=rhash.joaat)
    n, S, G = len(names), bytearray(0x60), bytearray()
    S += b''.join(struct.pack('<I', rhash.joaat(k)) for k in names)
    S += bytes(-len(S) % 16)
    ways = len(S)
    S += bytes(8 * n + 8 * (n % 2))
    struct.pack_into('<Q', S, 8, S0 + 0x40)
    struct.pack_into('<Q', S, 0x18, 1)
    struct.pack_into('<QHHI', S, 0x20, S0 + 0x60, n, n, 0)
    struct.pack_into('<QHHI', S, 0x30, S0 + ways, n, n, 0)
    for k, name in enumerate(names):
        s, g = split(files[name])
        G += bytes(-len(G) % 256)
        at, far = len(S), len(G)
        q = np.frombuffer(bytes(s), '<u8').copy()
        own, big = (q >= S0) & (q < S0 + len(s)), (q >= G0) & (q < G0 + len(g))
        q[own] += np.uint64(at)
        q[big] += np.uint64(far)
        q[1] = 0                                               # only the dictionary itself has a map of its pages
        struct.pack_into('<Q', S, ways + 8 * k, S0 + at)
        S += q.tobytes()
        S += bytes(-len(S) % 16)
        G += g
    G += bytes(-len(G) % 16)
    S[0x48], S[0x49] = 1 if len(S) <= 65536 else 2, 1 if len(G) <= 65536 else 2
    return resource(S, G, 0xB, 1)


def shared(blocks, files=FILES):
    """{block: number of its file} for [(block, x, y, size)]: neighbours together, all files about the same size"""
    out = {}

    def part(some, first, n):
        if n == 1 or len(some) < 2:
            out.update({b[0]: first for b in some})
            return
        ax = 1 if np.ptp([b[1] for b in some]) > np.ptp([b[2] for b in some]) else 2
        some = sorted(some, key=lambda b: (b[ax], b[0]))
        total, a = np.cumsum([b[3] for b in some]), n // 2
        cut = int(np.clip(np.searchsorted(total, total[-1] * a / n) + 1, 1, len(some) - 1))
        part(some[:cut], first, a), part(some[cut:], first + a, n - a)
    part(blocks, 0, files)
    return out


def main(settings, original, native, donor_folder, out, *more):
    import ls_drawn as D
    import ls_rage9 as L
    a, write = json.load(open(settings)), 'write' in more
    DW, ZDR = L.tools(a['vise'])
    sys.path[:0] = [a['ydr'], a['atlas']]
    import ydr
    from ls_soft_ground import turn
    shaders, leaf, models = json.load(open(a['shaders'])), [], set()
    for f in glob.glob(a['blocks'] + '/blocks_c*.json'):
        for rows in json.load(open(f)).values():
            for s, _, places in rows:
                if s in shaders and any(LEAF.search(r.get('diffusesampler', '')) for _, r in shaders[s]) and os.path.exists(f'{original}/{s}.ydr'):
                    models.add(s)
                    for sh, V, t in ydr.load(f'{original}/{s}.ydr'):
                        if LEAF.search(shaders[s][sh][1].get('diffusesampler', '')):
                            leaf += [(V[0][:, :3].astype(float) @ turn(p).T + np.array(p[:3]) + [-10850, 9090, 0])[t] for p in places]
    p = samples(np.concatenate(leaf))
    label = stretches(p)
    order = np.argsort(label, kind='stable')
    rows = [line(q) for q in np.split(p[order], np.flatnonzero(np.diff(label[order])) + 1)]
    print(len(models), 'old models,', len(rows), 'stretches,', round(sum(s[-1] for s, _ in rows)), 'm of leaves')

    near, far = ([shape(DW, ZDR, D, open(f'{native}/veg_tree_muscadine_{k}{e}', 'rb').read(), lod) for k in KINDS] for e, lod in (('.#ft', -1), ('_batchLod.#dr', 0)))
    lifts = [MIDDLE - middle(s) for s in near]
    blocks, n = collections.defaultdict(lambda: ([], [])), 0
    for along, places in rows:
        for kind, begin, turned in plants(along[-1], tuple(np.round(places[0], 1).tolist())):
            m = np.clip(begin + LONG / 2, 0, along[-1])
            b = tuple(int(np.interp(m, along, places[:, k]) // BLOCK) for k in (0, 1))
            for bag, kinds in zip(blocks[b], (near, far)):
                bag += laid(kinds[kind], lifts[kind], begin, turned, along, places)
            n += 1
    consts = bytearray(open(f'{donor_folder}/plain_consts.bin', 'rb').read())
    for i, v in NUMBERS.items():
        struct.pack_into('<f', consts, 4 * i, v)
    donors = []
    for f in sorted(glob.glob(donor_folder + '/*.#dr')):
        d = L.Donor(f, DW, ZDR, True)
        if d.cuts:
            donors.append(d)
    made, props, types = {}, [], []
    for k, b in enumerate(sorted(blocks)):
        q = np.concatenate([v[1] for v in blocks[b][0]])
        at = np.round((q.min(0) + q.max(0)) / 2)
        for name, bag, reach in ((f'lsx_vine_{k:02d}_0', blocks[b][0], NEAR), (f'lsy_vine_{k:02d}_0', blocks[b][1], FAR)):
            raw, lo, hi, tris, draws = model(L, DW, ZDR, donors, bytes(consts), name, bag, at)
            made[name] = raw
            types.append((name, lo, hi))
            props.append(dict(name=name, x=at[0], y=at[1], z=at[2], stream=reach))
            print(name, at.tolist(), tris, 'triangles', draws, 'parts', len(raw) >> 10, 'KB', flush=True)
    where = {b: f'ls_vines_{i}' for b, i in shared([(p['name'], p['x'], p['y'], len(made[p['name']])) for p in props if p['name'].startswith('lsx_')]).items()}
    where.update({p['name']: 'ls_vines_far' for p in props if p['name'].startswith('lsy_')})
    print(n, 'plants in', len(blocks), 'blocks;', len(props), 'objects in', len(set(where.values())), 'files;', sum(map(len, made.values())) >> 20, 'MB', 'written' if write else 'nothing written')
    if write:
        save(a, out, made, props, types, where)


def save(a, out, made, props, types, where):
    """the files, their types and the loader's list, in folders like the ones they belong in"""
    import convert_ls_rage9 as C
    import ls_land
    import map_types
    import rhash
    stream = out + '/stream/lsvines'
    os.makedirs(stream, exist_ok=True)
    for g in sorted(set(where.values())):
        with open(f'{stream}/{g}.zdd', 'wb') as f:
            f.write(together({k: made[k] for k in made if where[k] == g}))
    with open(f'{stream}/ls_vines.ztyp', 'wb') as f:
        f.write(C.archetypes(map_types, open(a['donor_typ'], 'rb').read(), 'prop_am_camera_action_01a', [(*t, ls_land.TRY[0]) for t in types], 1200.0, dicts=where))
    rows = [dict(name=p['name'], visual_hash64=f'0x{rhash.mm3_64(p["name"]):016X}', collision_hash64='0x0000000000000000', x=p['x'], y=p['y'], z=p['z'], stream=p['stream'], solid=0, rx=0.0, ry=0.0, rz=0.0) for p in props]
    with open(f'{out}/18_ls_vines.json', 'w') as f:
        json.dump({'format': 'gta6-ocean-bridge-addon-v1', 'props': rows}, f, indent=1)


if __name__ == '__main__':
    main(*sys.argv[1:])

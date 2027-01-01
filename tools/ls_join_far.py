"""Makes one object out of the far city pieces of a tile, since the loader shows only so many objects at once.

The far pieces of a tile lie in one file already. Nothing in it moves: the lists that say which parts a model has are written anew
behind the rest, for one model that has the parts of all of them, and the other models leave the file's table. Parts that draw nothing
(slots of the mould that stayed empty) are left out. The pieces of a tile have origins of their own, whole metres apart. A part moves to the
common one by the three numbers in front of its points and the middles of its clusters; the points themselves stay as they are.

A tile keeps more than one object where one would not do: most parts of one model (PARTS, what the game's own largest model has), a part
may lie 128 m from its origin, and pieces with different tables of tints stay apart, since a part may take its tint from there.
A tile that would not get fewer objects stays as it is.

usage: ls_join_far.py <settings.json> <list.json> <types.ztyp> <matches.pkl> <out folder> [write] [only names that start with this, ...]
settings: pieces (folder of the finished pieces), vise (script folder), jobs. matches: the record of what each part was made of.
The finished pieces are only read. The out folder gets stream/ (changed files and the types), the list and the record that fits them."""
import collections
import json
import os
import pickle
import re
import struct
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ls_drawn  # noqa: E402
import ls_rage9 as L  # noqa: E402

S0, G0 = 0x50000000, 0x60000000
PARTS = 144                                         # parts of one model
REACH = 127.9                                       # metres from the origin; the middle of a cluster is kept in 12 bits, in sixteenths
TILE = re.compile(r'(lsd_m?\d+_m?\d+)_(\d+)$')
DW = ZDR = None


class Part:
    """one part of a model that draws something; place: the origin of its model"""

    def __init__(self, r, d, model, i, place, piece):
        self.g, self.piece, self.place, self.slot = model.geometries[i], piece, np.array(place, float), i
        g = self.g
        self.shader = r.sp(r.sp(d.group + 16) + 8 * model.shaders[i])
        t = ls_drawn.corners(bytes(r.gfx[g.ib.data:g.ib.data + g.ib.count * g.ib.stride]))
        p = ls_drawn.positions(r.gfx, g.vb.data, ls_drawn._vertices(g), g.slots[0][1])
        self.tris = len(t)
        q = p[t]
        self.seen = bool((np.linalg.norm(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), axis=1) > 0).any())
        ball = r.sp(model.at + 24) + 32 * (i + 1)
        box = np.frombuffer(bytes(r.sys[ball:ball + 32]), '<f4')
        self.lo, self.hi = box[:3] + self.place, box[4:7] + self.place
        self.points = p[np.unique(t)] + self.place
        more = r.sp(d.at + 0xB0)                    # numbers that the model keeps for each of its parts
        first, end = struct.unpack_from('<2H', r.sys, r.sp(more + 48) + 4 * i)
        self.numbers = bytes(r.sys[r.sp(more) + 16 * i:r.sp(more) + 16 * i + 16])
        self.blocks = bytes(r.sys[r.sp(more + 64) + 80 * first:r.sp(more + 64) + 80 * end])


def u32(data, at):
    return struct.unpack_from('<I', data, at)[0]


def packed(system, graphics):
    """a loose file out of its two parts"""
    pad = lambda s: bytes(s) + bytes(-len(s) % (0x10000 if len(s) > 0x10000 else 16))
    s, g = pad(system), pad(graphics)
    return struct.pack('<4I', 0x38435352, 0x1FB1, 0xB | len(s), 1 | len(g)) + s + g


def resource_of(raw):
    return ZDR.Resource(raw[16:], struct.unpack_from('<I', raw, 8)[0] & 0x7FFFFFF0)


def roots(r):
    """{name number: where its model starts} of a file with several"""
    n = struct.unpack_from('<H', r.sys, 0x38)[0]
    return dict(zip(struct.unpack_from(f'<{n}I', r.sys, r.sp(0x20)), (r.sp(r.sp(0x30) + 8 * i) for i in range(n))))


def drawable(r, at):
    d = ZDR.Drawable(r, at)
    d.at = at
    lods = [x for x in d.lods if x]
    if len(lods) != 1 or len(lods[0]) != 1:
        raise ValueError('a piece has one level of detail with one model')
    return d, lods[0][0]


def tints(r, d):
    """the table of tints of a drawable: 1,024 colours, or nothing"""
    t = r.sp(d.group + 0x30)
    t = r.sp(t) if t is not None else None
    if t is None:
        return b''
    at, n = struct.unpack_from('<Q', r.sys, t + 0x18)[0] - G0, u32(r.sys, t + 8)
    return bytes(r.gfx[at:at + 4 * n])


def middle(parts):
    lo, hi = np.min([p.lo for p in parts], 0), np.max([p.hi for p in parts], 0)
    return lo, hi, np.round((lo + hi) / 2)


def shares(parts, most=None, reach=None):
    """the parts in as few groups as the limits allow, each together in one place"""
    most, reach = most or PARTS, reach or REACH
    lo, hi, at = middle(parts)
    wide = np.maximum(at - lo, hi - at)
    if wide.max() > reach:                          # from the bottom up, as far as one origin goes
        ax, out = int(wide.argmax()), [[]]
        for p in sorted(parts, key=lambda p: (p.lo[ax], p.hi[ax])):
            if out[-1] and max(p.hi[ax], max(q.hi[ax] for q in out[-1])) - min(q.lo[ax] for q in out[-1]) > 2 * reach - 1:
                out.append([])
            out[-1].append(p)
        if len(out) == 1:
            raise ValueError('a part is wider than one origin reaches')
        return [s for o in out for s in shares(o, most, reach)]
    n = -(-len(parts) // most)
    if n == 1:
        return [parts]
    mid = np.array([(p.lo + p.hi) / 2 for p in parts])
    order = np.argsort(mid[:, int(np.ptp(mid, axis=0).argmax())], kind='stable')
    return [[parts[i] for i in sorted(o)] for o in np.array_split(order, n)]


def moved(r, part, by):
    """moves a part by whole metres: its points keep their bytes"""
    g = part.g
    v, i = g.vb.data, g.ib.data
    lo = np.frombuffer(bytes(r.gfx[v + 96:v + 108]), '<f4').astype(float) + (by if u32(r.gfx, v + 108) == 2 else by[::-1])
    struct.pack_into('<3f', r.gfx, v + 96, *lo)
    n = u32(r.gfx, i) & 0x7FFFFFFF
    table = np.frombuffer(bytes(r.gfx[i + 12:i + 12 + 16 * n]), '<u4').reshape(-1, 4).copy()
    if (table[:, 2] >> 24).any():                   # large ground has coarser steps there
        raise ValueError('the clusters are not counted in sixteenths of a metre')
    cell = np.stack([table[:, 2] & 0xFFF, table[:, 2] >> 12 & 0xFFF, table[:, 3] & 0xFFF], 1).astype(int) + np.round(by * 16).astype(int)
    if cell.min() < 0 or cell.max() > 0xFFF:
        raise ValueError('a cluster is too far from the new origin')
    cell = cell.astype('<u4')
    table[:, 2] = table[:, 2] & 0xFF000000 | cell[:, 0] | cell[:, 1] << 12
    table[:, 3] = table[:, 3] & 0xFFFFF000 | cell[:, 2]
    r.gfx[i + 12:i + 12 + 16 * n] = table.tobytes()
    a, b = bytes(r.gfx[v:v + min(4096, g.vb.count * 4)]), bytes(r.gfx[i:i + min(4096, g.ib.count * g.ib.stride)])
    struct.pack_into('<Q', r.sys, g.at + 48, DW.fnv64(a + b) & ~0xFF)


def one_model(r, d, model, parts, origin):
    """turns a drawable of the file into one that has just these parts"""
    S, n = r.sys, len(parts)

    def put(data):
        S.extend(bytes(-len(S) % 16))
        S.extend(data)
        return S0 + len(S) - len(data)
    shaders = list(dict.fromkeys(p.shader for p in parts))
    lo, hi = np.min([p.lo for p in parts], 0) - origin, np.max([p.hi for p in parts], 0) - origin
    q = np.concatenate([p.points for p in parts]) - origin
    centre = (lo + hi) / 2
    radius = float(np.linalg.norm(q - centre, axis=1).max()) + .001
    box = lambda a, b: struct.pack('<8f', *a, a[0], *b, b[0])
    struct.pack_into('<Q', S, model.at + 8, put(struct.pack(f'<{n}Q', *(S0 + p.g.at for p in parts))))
    struct.pack_into('<Q', S, model.at + 24, put(box(lo, hi) + b''.join(box(p.lo - origin, p.hi - origin) for p in parts)))
    struct.pack_into('<Q', S, model.at + 32, put(struct.pack(f'<{n}H', *(shaders.index(p.shader) for p in parts))))
    struct.pack_into('<2H', S, model.at + 16, n, n)
    struct.pack_into('<H', S, model.at + 22, n)
    S[model.at + 0x30], S[model.at + 0x35] = 2 * n >> 8, 2 * n & 255
    struct.pack_into('<H', S, model.at + 0x36, n)
    struct.pack_into('<Q', S, d.group + 16, put(struct.pack(f'<{len(shaders)}Q', *(S0 + s for s in shaders))))
    struct.pack_into('<2H', S, d.group + 24, len(shaders), len(shaders))
    struct.pack_into('<3ff3f', S, d.at + 32, *centre, radius, *lo)
    struct.pack_into('<3f', S, d.at + 64, *hi)
    mask = 0                                        # in which passes something is drawn
    for s in shaders:
        mask |= S[s + 0x3C]
    S[d.at + 0x80] = mask
    struct.pack_into('<Q', S, d.at + 0xD0, 0)       # what the mould kept there is about the mould's own shape; few stock models have it
    blocks, ranges, first = b'', b'', 0
    for p in parts:
        b = np.frombuffer(p.blocks, '<f4').reshape(-1, 20).copy()
        b[:, :3] += (p.place - origin).astype('f4')
        blocks += b.tobytes()
        ranges += struct.pack('<2H', first, first + len(b))
        first += len(b)
    more = r.sp(d.at + 0xB0)
    struct.pack_into('<H', S, r.sp(more + 32) + 2, n)
    for k, data, count in ((0, b''.join(p.numbers for p in parts), 4 * n), (3, ranges, n), (4, blocks, first)):
        struct.pack_into('<Q2H', S, more + 16 * k, put(data), count, count)
    return lo, hi


def join(raw, tile, places, joaat):
    """places: {number of the piece: its origin}. -> None if it would not get fewer, or (file, [(name, origin, lo, hi, parts)])"""
    r = resource_of(raw)
    where = roots(r)
    if len(where) != len(places):
        raise ValueError(f'{tile}: {len(where)} models in the file, {len(places)} in the list')
    sets, lists = collections.OrderedDict(), collections.Counter()
    drawables = {}
    for k in sorted(places):
        d, m = drawables[k] = drawable(r, where[joaat(f'{tile}_{k}')])
        if any(x != round(x) for x in places[k]):
            raise ValueError(f'{tile}_{k} does not stand on whole metres')
        lists.update(x for g in m.geometries for x in (g.vb.data, g.ib.data))
        table = tints(r, d)
        for i in range(len(m.geometries)):
            p = Part(r, d, m, i, places[k], k)
            if p.seen:
                sets.setdefault(table, []).append(p)
    if max(lists.values()) > 1:
        raise ValueError(f'{tile}: two parts share a list')
    groups = [g for s in sets.values() for g in shares(s)]
    if len(groups) >= len(places):
        return None
    free, rows = list(places), []
    owners = []                                     # a drawable of the same set for each group: it brings the table of tints
    for g in groups:
        k = next(p.piece for p in g if p.piece in free) if any(p.piece in free for p in g) else None
        if k is None:
            table = tints(r, drawables[g[0].piece][0])
            k = next((x for x in free if tints(r, drawables[x][0]) == table), None)
        if k is None:
            return None
        free.remove(k)
        owners.append(k)
    for k, g, n in zip(owners, groups, range(len(groups))):
        origin = middle(g)[2]
        for p in g:
            if (p.place != origin).any():
                moved(r, p, p.place - origin)
        lo, hi = one_model(r, *drawables[k], g, origin)
        rows.append((f'{tile}_{n}', origin.tolist(), lo.tolist(), hi.tolist(), g))
    table = sorted((joaat(name), drawables[k][0].at) for (name, *_), k in zip(rows, owners))
    for i, (h, at) in enumerate(table):             # the file's own table gets shorter in place
        struct.pack_into('<I', r.sys, r.sp(0x20) + 4 * i, h)
        struct.pack_into('<Q', r.sys, r.sp(0x30) + 8 * i, S0 + at)
    for i in range(len(table), len(places)):
        struct.pack_into('<I', r.sys, r.sp(0x20) + 4 * i, 0)
        struct.pack_into('<Q', r.sys, r.sp(0x30) + 8 * i, 0)
    for at in (0x28, 0x38):
        struct.pack_into('<2H', r.sys, at, len(table), len(table))
    pages = r.sp(8)
    r.sys[pages + 8], r.sys[pages + 9] = 1 if len(r.sys) <= 65536 else 2, 1 if len(r.gfx) <= 65536 else 2
    return packed(r.sys, r.gfx), rows


def compare(old, new, tile, places, now, joaat):
    """reads both files again: the farthest a corner went (m), and that every part has its material, its points and its triangles.
    now: {name: origin}"""
    a, b = resource_of(old), resource_of(new)
    before, far = {}, 0.
    for k, at in places.items():
        d, m = drawable(a, roots(a)[joaat(f'{tile}_{k}')])
        before.update({p.g.at: (p, d) for p in (Part(a, d, m, i, at, k) for i in range(len(m.geometries))) if p.seen})
    for name, at in now.items():
        d, m = drawable(b, roots(b)[joaat(name)])
        for i in range(len(m.geometries)):
            q = Part(b, d, m, i, at, 0)
            p, had = before.pop(q.g.at)
            g, h = p.g, q.g
            cut = lambda r, g: (bytes(r.gfx[g.vb.data:g.vb.data + 96]), bytes(r.gfx[g.vb.data + 108:g.vb.data + 4 * g.vb.count]),
                                ls_drawn.corners(bytes(r.gfx[g.ib.data:g.ib.data + g.ib.count * g.ib.stride])).tobytes())
            if cut(a, g) != cut(b, h) or p.shader != q.shader or p.numbers != q.numbers or tints(a, had) != tints(b, d):
                raise ValueError(f'{name}: part {i} is not what it was')
            far = max(far, float(np.abs(p.points - q.points).max()))
            if (q.points < q.lo - 1e-4).any() or (q.points > q.hi + 1e-4).any():
                raise ValueError(f'{name}: part {i} leaves its box')
            n = u32(b.gfx, h.ib.data) & 0x7FFFFFFF
            clusters_hold(b, h, n, q.points - q.place)
        q = np.array([d.bmin, d.bmax])
        if (np.abs(q) > 128).any():
            raise ValueError(f'{name} is too large for its origin')
    if before:
        raise ValueError(f'{tile}: {len(before)} parts are gone')
    return far


def clusters_hold(r, g, n, points):
    """every point of a cluster lies in the ball that the game draws it by"""
    table = np.frombuffer(bytes(r.gfx[g.ib.data + 12:g.ib.data + 12 + 16 * n]), '<u4').reshape(-1, 4)
    p = ls_drawn.positions(r.gfx, g.vb.data, ls_drawn._vertices(g), g.slots[0][1])
    t = ls_drawn.corners(bytes(r.gfx[g.ib.data:g.ib.data + g.ib.count * g.ib.stride]))
    size = (table[:, 0] >> 7 & 0x7F) + 1
    whose = np.repeat(np.arange(n), size)
    mid = (np.stack([table[:, 2] & 0xFFF, table[:, 2] >> 12 & 0xFFF, table[:, 3] & 0xFFF], 1).astype(float) - 2048 + .5) / 16
    reach = np.frombuffer((table[:, 0] >> 16).astype('<u2').tobytes(), '<f2').astype(float)
    away = np.linalg.norm(p[t] - mid[whose][:, None], axis=2).max(1)
    if len(whose) != len(t) or (away > reach[whose] + 1e-3).any():
        raise ValueError('a triangle lies outside its cluster')


def types(raw, mt, mm3, bounds, gone):
    """the types without those of the vanished pieces, and with the bounds {name: (lo, hi)}; the kept records move together"""
    m = mt.Meta(raw[16:])
    arr, ways = mt._archetypes(m)
    block = ways[0] & mt.BLOCK_MASK
    size = m.structs[m.blocks[block - 1][0]][0]
    at = lambda f: m.field('CBaseArchetypeDef', f)
    bounds, gone = {mm3(k): v for k, v in bounds.items()}, {mm3(k) for k in gone}
    first = ways[0] >> 20
    if list(ways) != [block | (first + i * size) << 20 for i in range(len(ways))]:
        raise ValueError('the types do not lie in one row')
    begin = m.where(ways[0], size * len(ways))
    kept, met = [], set()
    for i in range(len(ways)):
        t = bytearray(m.s[begin + i * size:begin + (i + 1) * size])
        name = struct.unpack_from('<Q', t, 8)[0]
        met.add(name)
        if name in gone:
            continue
        if name in bounds:
            lo, hi = bounds[name]
            c = [(x + y) / 2 for x, y in zip(lo, hi)]
            for f, v in (('bbMin', lo), ('bbMax', hi), ('bsCentre', c)):
                struct.pack_into('<3f', t, at(f), *v)
            struct.pack_into('<f', t, at('bsRadius'), sum((x - y) ** 2 for x, y in zip(hi, c)) ** .5)
        kept.append(bytes(t))
    if not met >= gone | set(bounds):
        raise ValueError('a piece has no type')
    less = len(ways) - len(kept)
    m.s[begin:begin + size * len(ways)] = b''.join(kept) + bytes(size * less)
    items = m.u64(arr)
    row = m.where(items, 8 * len(ways))
    m.s[row:row + 8 * len(ways)] = struct.pack(f'<{len(kept)}Q', *ways[:len(kept)]) + bytes(8 * less)
    struct.pack_into('<2H', m.s, arr + 8, len(kept), len(kept))
    for b, step in ((block, size), (items & mt.BLOCK_MASK, 8)):      # both rows are the last thing in their block
        name, length, _ = m.blocks[b - 1]
        entry = m.u64(0x38) - mt.BASE + (b - 1) * 16
        if (ways[0] >> 20 if b == block else items >> 20) + step * len(ways) != length:
            raise ValueError('something lies behind the types')
        struct.pack_into('<I', m.s, entry + 4, length - step * less)
    return raw[:16] + bytes(m.s), len(ways), len(kept)


def start(a):
    global DW, ZDR
    DW, ZDR = L.tools(a['vise'])


def one(job):
    import rhash
    a, f, tile, places, out = job
    with open(f'{a["pieces"]}/{f}', 'rb') as x:
        raw = x.read()
    made = join(raw, tile, places, rhash.joaat)
    if made is None:
        return f, tile, None, 0, len(raw), len(raw)
    new, rows = made
    far = compare(raw, new, tile, places, {name: at for name, at, *_ in rows}, rhash.joaat)
    if out:
        with open(f'{out}/stream/{f}', 'wb') as x:
            x.write(new)
    return f, tile, [(name, at, lo, hi, [(p.piece, p.slot, p.tris, p.shader) for p in parts]) for name, at, lo, hi, parts in rows], far, len(raw), len(new)


def record(old, order, rows):
    """the record's entry of a joined file: [(origin, a row for each part with two triangles or more)], in the order of the file.
    old: the entry before, with its pieces in `order`"""
    was = {k: list(r) for k, (_, r) in zip(order, old)}
    return lambda slots: [(tuple(at), [was[k][slots[k, i]] for k, i, n, _ in parts if n > 1]) for _, at, _, _, parts in rows]


def main(settings, listed, typed, matches, out, *more):
    only, write = tuple(m for m in more if m != 'write'), 'write' in more
    with open(settings) as f:
        a = json.load(f)
    with open(listed) as f:
        whole = json.load(f)
    tiles = collections.defaultdict(dict)
    for p in whole['props']:
        m = TILE.match(p['name'])
        if m and (not only or p['name'].startswith(only)):
            tiles[m[1]][int(m[2])] = (p['x'], p['y'], p['z'])
    start(a)
    import map_types
    import rhash
    files = {}
    for f in sorted(os.listdir(a['pieces'])):
        m = re.search(r'lsd_m?\d+_m?\d+(?=_)', f)
        if m and f.endswith('.zdd') and m[0] in tiles:
            files.setdefault(m[0], []).append(f)
    odd = [t for t in tiles if len(files.get(t, ())) != 1]
    if odd:
        sys.exit(f'not one file: {odd[:5]}')
    if write:
        os.makedirs(out + '/stream', exist_ok=True)
    jobs = [(a, files[t][0], t, tiles[t], out if write else None) for t in sorted(tiles)]
    with ProcessPoolExecutor(int(a.get('jobs', 5)), initializer=start, initargs=(a,)) as ex:
        done = list(ex.map(one, jobs, chunksize=4))
    changed = [d for d in done if d[2]]
    new = {name: (at, lo, hi) for d in changed for name, at, lo, hi, _ in d[2]}
    gone = {f'{t}_{k}' for _, t, *_ in changed for k in tiles[t]} - set(new)
    props = []
    for p in whole['props']:
        if p['name'] in gone:
            continue
        if p['name'] in new:
            at, lo, _ = new[p['name']]
            p = dict(p, x=at[0], y=at[1], z=at[2], low=round(lo[2], 4))
        props.append(p)
    with open(typed, 'rb') as f:
        kinds, had, have = types(f.read(), map_types, rhash.mm3_64, {k: v[1:] for k, v in new.items()}, gone)
    parts = [len(x[4]) for d in changed for x in d[2]]
    print(len(tiles), 'tiles,', len(changed), 'joined;', sum(map(len, tiles.values())), 'objects before,', sum(map(len, tiles.values())) - len(gone), 'after; most parts', max(parts, default=0))
    print('farthest a corner went', max((d[3] for d in changed), default=0), 'm;', sum(d[4] for d in done) >> 20, 'MB before,', sum(d[5] for d in done) >> 20, 'after, largest', max(d[5] for d in done) >> 10, 'KB; types', had, '->', have, 'written' if write else 'nothing written')
    if not write:
        return
    with open(matches, 'rb') as f:
        known = pickle.load(f)
    for f, tile, rows, *_ in changed:
        with open(f'{a["pieces"]}/{f}', 'rb') as x:
            r = resource_of(x.read())
        where = roots(r)
        order = sorted(tiles[tile], key=lambda k: list(where).index(rhash.joaat(f'{tile}_{k}')))
        slots = {}
        for k in order:
            d, m = drawable(r, where[rhash.joaat(f'{tile}_{k}')])
            n = 0
            for i, g in enumerate(m.geometries):
                if u32(r.sys, g.desc + 8) >> 16 > 1:
                    slots[k, i] = n
                    n += 1
        made = record(known['files'][f], order, rows)(slots)
        table = sorted(range(len(rows)), key=lambda i: rhash.joaat(rows[i][0]))
        known['files'][f] = [made[i] for i in table]
    with open(f'{out}/{os.path.basename(matches)}', 'wb') as f:
        pickle.dump(known, f)
    with open(f'{out}/{os.path.basename(listed)}', 'w') as f:
        json.dump(dict(whole, props=props), f, indent=1)
    with open(f'{out}/stream/{os.path.basename(typed)}', 'wb') as f:
        f.write(kinds)


if __name__ == '__main__':
    main(*sys.argv[1:])

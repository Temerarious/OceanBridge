"""Makes one object out of every two by two tiles of far ground, since the loader shows only so many objects at once.

Only ground without collision: the tiles lsland_f..., 512 m wide, that lie a little lower than the near ones. The loader neither hides them nor
changes them for others; near ground is simply laid on top of them. Four of them become lsland_w..., 1024 m wide, one model with four parts.
The points keep their bytes: a part moves by the three numbers in front of its points, and its clusters are counted in coarser steps
where they come to lie farther out. A joined tile reaches as much farther as its middle lies from the middles of the four, so nothing
disappears earlier than before. A tile whose three neighbours are missing stays as it is. The 1024 m tiles lsland_h... stay too.

Can be run again at any time, and has to be run after ls_rebuild_land.py: that makes the types anew, with one distance for all.

usage: ls_join_ground.py <settings.json of ls_rebuild_land.py> <out folder> [write]
       ls_join_ground.py <settings.json of ls_rebuild_land.py> <folder for the old files> place
settings that matter here: list, stream, vise, donor_typ. write: new files, types and list go to the out folder; what is there now is only read.
place: puts them where the list and the tiles are; the joined tiles, the types and the list go to the folder for the old files first."""
import collections
import hashlib
import json
import math
import os
import re
import shutil
import struct
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ls_drawn  # noqa: E402
import ls_join_far as J  # noqa: E402

S0, G0 = J.S0, J.G0
WIDE = 512                                      # metres of a tile
SIGHT = 6000.0                                  # metres that the types of all ground have
QUARTER, WHOLE = re.compile(r'lsland_f(m?\d+)_(m?\d+)$'), re.compile(r'lsland_w')
ROOT = [0x08, 0x10, 0x50, 0xA8, 0xB0]           # all that the model of a far tile leads to: a tile with collision has more


def fours(props):
    """{name of the joined tile: [its four tiles, west and south first]}"""
    tiles = {(p['x'], p['y']): p for p in props if QUARTER.match(p['name']) and not p['solid']}
    if not tiles:
        return {}
    x0, y0 = (min(k[i] for k in tiles) for i in (0, 1))
    blocks = collections.defaultdict(list)
    for (x, y), p in sorted(tiles.items()):
        i, j = (x - x0) / WIDE, (y - y0) / WIDE
        if i != int(i) or j != int(j):
            raise ValueError(f'{p["name"]} lies beside the others')
        blocks[x - x0 - i % 2 * WIDE, y - y0 - j % 2 * WIDE].append(p)
    return {'lsland_w' + b[0]['name'][8:]: b for b in blocks.values() if len(b) == 4 and len({p['stream'] for p in b}) == 1}


def one_file(raws):
    """the files behind each other as one: every pointer moves along with its file. -> resource, where each begins"""
    S, G, starts = bytearray(), bytearray(), []
    for raw in raws:
        r = J.resource_of(raw)
        S += bytes(-len(S) % 16)
        G += bytes(-len(G) % 256)
        q = np.frombuffer(bytes(r.sys), '<u8').copy()
        own, big = (q >= S0) & (q < S0 + len(r.sys)), (q >= G0) & (q < G0 + len(r.gfx))
        if np.flatnonzero(own[:28]).tolist() != [o // 8 for o in ROOT]:
            raise ValueError('not a tile of far ground')
        q[own] += np.uint64(len(S))
        q[big] += np.uint64(len(G))
        if starts:
            q[1] = 0                            # only the file itself has a map of its pages
        starts.append(len(S))
        S += q.tobytes()
        G += r.gfx
    return J.ZDR.Resource(bytes(S + G), len(S)), starts


def half_up(x):
    """half floats that are not below x"""
    h = np.asarray(x, '<f2')
    return np.where(h.astype(float) < x, np.nextafter(h, np.array(np.inf, '<f2')), h).astype('<f2')


def clusters(table):
    """(middles, radii, steps) of the clusters of a part; a step of k counts in sixteenths of a metre times 2 to the k"""
    k = (table[:, 2] >> 28).astype(int)
    cell = np.stack([table[:, 2] & 0xFFF, table[:, 2] >> 12 & 0xFFF, table[:, 3] & 0xFFF], 1).astype(float) - 2048
    return (cell + .5) * (2. ** k)[:, None] / 16, (table[:, 0] >> 16).astype('<u2').view('<f2').astype(float), k


def shifted(table, by):
    """the clusters of a part that moves by whole metres; where the steps get coarser, the ball grows by what its middle shifts"""
    mid, reach, k = clusters(table)
    want = mid + by
    for _ in range(16):
        cell = np.floor(want * 16 / (2. ** k)[:, None])
        out = ((cell < -2048) | (cell > 2047)).any(1)
        if not out.any():
            break
        k = k + out
    if k.max() > 15:
        raise ValueError('a cluster is too far from the new origin')
    off = np.linalg.norm((cell + .5) * (2. ** k)[:, None] / 16 - want, axis=1)
    new = table.copy()
    c = (cell + 2048).astype('<u4')
    new[:, 2] = table[:, 2] & 0x0F000000 | c[:, 0] | c[:, 1] << 12 | k.astype('<u4') << 28
    new[:, 3] = table[:, 3] & 0xFFFFF000 | c[:, 2]
    grown = np.where(off > 0, half_up(reach + off), reach).astype('<f2').view('<u2').astype('<u4')
    new[:, 0] = table[:, 0] & 0xFFFF | grown << 16
    return new


def table_of(r, g):
    n = J.u32(r.gfx, g.ib.data)
    if n >> 30 != 2:
        raise ValueError('an unknown kind of corner list')
    return np.frombuffer(bytes(r.gfx[g.ib.data + 12:g.ib.data + 12 + 16 * (n & 0x3FFFFFFF)]), '<u4').reshape(-1, 4)


def moved(r, part, by):
    """moves a part by whole metres: its points keep their bytes"""
    g = part.g
    v, i = g.vb.data, g.ib.data
    flip = 1 if J.u32(r.gfx, v + 108) == 2 else -1
    lo = np.frombuffer(bytes(r.gfx[v + 96:v + 108]), '<f4').astype(float) + by[::flip]
    struct.pack_into('<3f', r.gfx, v + 96, *lo)
    table = shifted(table_of(r, g), by)
    r.gfx[i + 12:i + 12 + table.nbytes] = table.tobytes()
    lists = bytes(r.gfx[v:v + 4 * g.vb.count]) + bytes(r.gfx[i:i + g.ib.stride * g.ib.count])
    struct.pack_into('<Q', r.sys, g.at + 48, struct.unpack('<Q', hashlib.blake2b(lists, digest_size=8).digest())[0] & ~0xFF)


def parts_of(r, at, place, piece):
    d, m = J.drawable(r, at)
    parts = [J.Part(r, d, m, i, place, piece) for i in range(len(m.geometries))]
    if len(parts) == 1:                         # a model with one part has one box for both
        parts[0].lo, parts[0].hi = np.add(d.bmin, place), np.add(d.bmax, place)
    return d, m, parts


def join(raws, places, name):
    """-> (file, its middle, lo, hi)"""
    r, starts = one_file(raws)
    got = [parts_of(r, at, p, k) for k, (at, p) in enumerate(zip(starts, places))]
    origin = np.mean(places, 0)
    if (origin != np.round(origin)).any() or (np.array(places) != np.round(places)).any():
        raise ValueError(f'{name} does not stand on whole metres')
    parts = [p for _, _, ps in got for p in ps]
    for p in parts:
        moved(r, p, p.place - origin)
    d, m, _ = got[0]
    lo, hi = J.one_model(r, d, m, parts, origin)
    r.sys.extend(bytes(-len(r.sys) % 16))
    struct.pack_into('<Q', r.sys, 0xA8, S0 + len(r.sys))
    r.sys.extend(name.encode() + bytes(16 - len(name) % 16))
    pages = r.sp(8)
    r.sys[pages + 8], r.sys[pages + 9] = 1 if len(r.sys) <= 65536 else 2, 1 if len(r.gfx) <= 65536 else 2
    return J.packed(r.sys, r.gfx), origin.tolist(), lo.tolist(), hi.tolist()


def plain(r, at, size):
    """a stretch of the first part of a file, without its pointers"""
    q = np.frombuffer(bytes(r.sys[at:at + size // 8 * 8]), '<u8')
    return np.where((q >= S0) & (q < S0 + len(r.sys)) | (q >= G0) & (q < G0 + len(r.gfx)), np.uint64(0), q).tobytes()


def material(r, shader):
    """what a part is drawn with: its kind, its numbers and its pictures"""
    size = struct.unpack_from('<H', r.sys, shader + 0x3A)[0]
    pictures = {k: None if v is None else struct.unpack_from('<Q', r.sys, v + 8)[0] for k, v in J.DW.texture_records(r, shader).items()}
    return J.u32(r.sys, shader), plain(r, shader + 0x28, 0x18), plain(r, r.sp(shader + 8), size), pictures


def compare(raws, places, new, origin):
    """reads all files again: the farthest a point went (m), and that every part has its points, triangles and material"""
    b = J.resource_of(new)
    _, m, now = parts_of(b, 0, origin, 0)
    far = 0.
    if len(now) != len(raws):
        raise ValueError('a part is missing')
    for raw, place, q in zip(raws, places, now):
        a = J.resource_of(raw)
        p = parts_of(a, 0, place, 0)[2][0]
        g, h = p.g, q.g
        text = lambda r, g: (bytes(r.gfx[g.vb.data:g.vb.data + 96]), bytes(r.gfx[g.vb.data + 108:g.vb.data + 4 * g.vb.count]),
                             ls_drawn.corners(bytes(r.gfx[g.ib.data:g.ib.data + g.ib.count * g.ib.stride])).tobytes(), plain(r, g.format, 0x140))
        if text(a, g) != text(b, h) or material(a, p.shader) != material(b, q.shader) or p.numbers != q.numbers:
            raise ValueError(f'the part of {place} is not what it was')
        far = max(far, float(np.abs(p.points - q.points).max()))
        if (q.points < q.lo - 1e-3).any() or (q.points > q.hi + 1e-3).any():
            raise ValueError(f'the part of {place} leaves its box')
        table = table_of(b, h)
        mid, reach, _ = clusters(table)
        whose = np.repeat(np.arange(len(table)), (table[:, 0] >> 7 & 0x7F) + 1)
        corners = ls_drawn.corners(bytes(b.gfx[h.ib.data:h.ib.data + h.ib.count * h.ib.stride]))
        away = np.linalg.norm(ls_drawn.positions(b.gfx, h.vb.data, ls_drawn._vertices(h), h.slots[0][1])[corners] - mid[whose][:, None], axis=2).max(1)
        if (away > reach[whose] + 1e-3).any():
            raise ValueError('a triangle lies outside its cluster')
    return far


def types(a, rows, far):
    """the types of all tiles as ls_rebuild_land.py makes them, and a distance of their own for some: {name: metres}"""
    import convert_ls_rage9 as C
    import ls_land
    import map_types as mt
    import rhash
    raw = C.archetypes(mt, open(a['donor_typ'], 'rb').read(), 'prop_am_camera_action_01a', [(*r, ls_land.TRY[0]) for r in rows], SIGHT)
    return farther(raw, mt, {rhash.mm3_64(k): v for k, v in far.items()})


def farther(raw, mt, far):
    """sets the distance of the types {name number: metres}"""
    m = mt.Meta(raw[16:])
    left = dict(far)
    for w in mt._archetypes(m)[1]:
        at = m.where(w, 16)
        v = left.pop(struct.unpack_from('<Q', m.s, at + 8)[0], None)
        if v is not None:
            struct.pack_into('<f', m.s, at + m.field('CBaseArchetypeDef', 'lodDist'), v)
    if left:
        raise ValueError('a tile has no type')
    return raw[:16] + bytes(m.s)


def start(a):
    J.start(a)


def one(job):
    a, name, four, out = job
    raws = [open(f'{a["stream"]}/{p["name"]}.zdr', 'rb').read() for p in four]
    places = [(p['x'], p['y'], p['z']) for p in four]
    new, origin, lo, hi = join(raws, places, name)
    far = compare(raws, places, new, origin)
    if out:
        with open(f'{out}/{name}.zdr', 'wb') as f:
            f.write(new)
    return name, origin, lo, hi, far, sum(map(len, raws)), len(new)


def box_of(path):
    with open(path, 'rb') as f:
        b = f.read(128)
    return struct.unpack_from('<3f', b, 16 + 0x30), struct.unpack_from('<3f', b, 16 + 0x40)


def new_list(props, blocks, made, mm3):
    """the list with the joined tiles in the place of the first of their four"""
    first, gone = {b[0]['name']: n for n, b in blocks.items()}, {p['name'] for b in blocks.values() for p in b}
    out = []
    for p in props:
        if p['name'] in first:
            n = first[p['name']]
            at, lo = made[n][1], made[n][2]
            reach = p['stream'] + math.ceil(WIDE / 2 * 2 ** .5)
            p = dict(p, name=n, visual_hash64=f'0x{mm3(n):016X}', x=at[0], y=at[1], z=at[2], stream=float(reach), low=round(lo[2], 4))
        elif p['name'] in gone:
            continue
        out.append(p)
    return out


def main(settings, out, do=''):
    if do not in ('', 'write', 'place'):
        sys.exit(__doc__)
    a = json.load(open(settings))
    whole = json.load(open(a['list']))
    start(a)
    import rhash
    blocks = fours(whole['props'])
    have = {p['name'] for p in whole['props']}
    if have & set(blocks) or any(os.path.exists(f'{a["stream"]}/{n}.zdr') for n in blocks):
        sys.exit('joined tiles and their parts stand beside each other')
    fresh = out + ('/stream' if do == 'write' else '/new')
    if do:
        os.makedirs(fresh, exist_ok=True)
    with ProcessPoolExecutor(min(5, int(a.get('jobs', 5))), initializer=start, initargs=(a,)) as ex:
        made = {m[0]: m for m in ex.map(one, [(a, n, b, fresh if do else None) for n, b in blocks.items()], chunksize=2)}
    props = new_list(whole['props'], blocks, made, rhash.mm3_64)
    rows = [(p['name'], *(made[p['name']][2:4] if p['name'] in made else box_of(f'{a["stream"]}/{p["name"]}.zdr'))) for p in props]
    far = {p['name']: SIGHT + math.ceil(WIDE / 2 * 2 ** .5) for p in props if WHOLE.match(p['name'])}
    kinds = types(a, rows, far)
    print(len(whole['props']), 'objects before,', len(props), 'after;', len(made), 'new ones, farthest a point went', max((m[4] for m in made.values()), default=0), 'm;',
          sum(m[5] for m in made.values()) >> 20, 'MB before,', sum(m[6] for m in made.values()) >> 20, 'after, largest', max((m[6] for m in made.values()), default=0) >> 10, 'KB;', do or 'nothing written')
    if not do:
        return
    with open(fresh + '/ls_land.ztyp', 'wb') as f:
        f.write(kinds)
    gone = [p['name'] + '.zdr' for b in blocks.values() for p in b]
    with open(out + ('/' if do == 'write' else '/new/') + os.path.basename(a['list']), 'w') as f:
        json.dump(dict(whole, props=props), f, indent=1)
    if do == 'write':
        with open(out + '/remove.txt', 'w') as f:
            f.write('\n'.join(gone) + '\n')
        return
    place(a, out, fresh, gone)


def place(a, out, fresh, gone):
    """the old files go to `out` (what is there already stays: it is older), the new ones to their places"""
    for p in (a['stream'] + '/ls_land.ztyp', a['list']):
        if not os.path.exists(f'{out}/{os.path.basename(p)}'):
            shutil.copy2(p, out)
    taken = [n for n in gone if os.path.exists(f'{out}/{n}')]
    if taken:
        sys.exit(f'{out} has other files of these names already, nothing placed: {taken[:3]}')
    for n in gone:
        shutil.copy2(f'{a["stream"]}/{n}', f'{out}/{n}')
    for n in sorted(os.listdir(fresh)):
        to = a['list'] if n == os.path.basename(a['list']) else f'{a["stream"]}/{n}'
        shutil.copy2(f'{fresh}/{n}', to + '.tmp')
        os.replace(to + '.tmp', to)
        os.remove(f'{fresh}/{n}')
    for n in gone:
        os.remove(f'{a["stream"]}/{n}')


if __name__ == '__main__':
    main(*sys.argv[1:])

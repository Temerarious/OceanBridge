"""Makes the near land tiles again from one set of heights and one set of paints, so that no pass undoes another.

usage: ls_rebuild_land.py <settings.json> [tile ...]        only tiles that come out different are written; `keep_in` gets the old ones first
settings: land, looks {name: mould, sign (a picture that only it has), paint (.npy; without one a tile keeps the paint it has), paint_at}, atlas, vise, donor_typ, list (00_ls_land.json), stream (lsland), keep_in, tmp"""
import collections
import hashlib
import json
import os
import shutil
import struct
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
EDGE = 16
PAINTS = 24, 25, 26, 28, 29, 30                 # parts of a point that say which ground shows there, and how its pictures lie


def earth_for_sand(w, z, inland):
    """what no paint claims is drawn as beach sand: on slopes and inland it becomes earth"""
    left = np.clip(255 - w[..., :3].astype(int).sum(2), 0, 255)
    gy, gx = np.gradient(z.astype('f4'), 1.0)
    on = (z > 25.0) | ((z > 3.5) & (np.hypot(gx, gy) > .22))
    if inland:
        on |= z > 4.0
    out = w.copy()
    out[..., 2] = np.where(on, np.clip(w[..., 2].astype(int) + left, 0, 255), w[..., 2]).astype(np.uint8)
    return np.ascontiguousarray(out)


def look_of(data, looks):
    """which set of grounds a finished tile wears"""
    got = [k for k, v in looks.items() if struct.pack('<Q', int(v['sign'], 16)) in data]
    if len(got) != 1:
        raise ValueError(f'the grounds of a tile are not clear: {got}')
    return got[0]


def with_paint_of(was, S, V, at):
    """new heights under the paint that a finished tile has: both list their points in the same order"""
    size = struct.unpack_from('<I', was, 8)[0] & 0x7FFFFFF0
    old, new = was[16 + size:16 + size + len(V)], bytearray(V)
    if len(old) != len(V):
        raise ValueError('the tiles are not alike')
    first, form = at['points'], at['format']
    data = struct.unpack_from('<Q', S, first + 24)[0] - 0x60000000
    plan = [(struct.unpack_from('<I', S, form + 4 * i)[0], S[form + 0xD0 + i]) for i in range(52)]
    (a, size), (b, _) = sorted(p for p in plan if p[1])[:2]      # each part lies whole behind the one before
    count = (b - a) // size
    for slot in PAINTS:
        o, n = plan[slot]
        new[data + o:data + o + n * count] = old[data + o:data + o + n * count]
    second = struct.unpack_from('<Q', S, at['index'] + 24)[0] - 0x60000000
    points, index = (4 * struct.unpack_from('<I', S, at[k] + 8)[0] for k in ('points', 'index'))
    sum_ = hashlib.blake2b(bytes(new[data:data + points] + new[second:second + index]), digest_size=8).digest()
    struct.pack_into('<Q', S, at['part'] + 0x30, struct.unpack('<Q', sum_)[0] & ~0xFF)
    return bytes(new)


def start(a):
    global A, G, LL, MK, P
    A = a
    import ls_land_all
    G, LL = ls_land_all, ls_land_all.LL
    tmp = os.path.join(a['tmp'], str(os.getpid()))
    os.makedirs(tmp, exist_ok=True)
    np.save(tmp + '/low.npy', np.zeros((1, 1), 'f4'))
    LL.setup(dict(atlas=a['atlas'], mould=a['looks']['town']['mould'], land=a['land'], tmp=tmp, out=tmp))
    import pieces
    MK = {k: pieces.Maker(v['mould'], -30.0) for k, v in a['looks'].items()}
    P = {k: np.load(v['paint'], mmap_mode='r') for k, v in a['looks'].items() if v.get('paint')}
    a['mine'] = tmp


def tile(job):
    """the bytes of one 256 m tile"""
    name, x, y = job
    path = os.path.join(A['stream'], name + '.zdr')
    was = open(path, 'rb').read()
    look = look_of(was, A['looks'])
    z, w = LL.part(x, y, 256, EDGE, False)
    n = 256 + 2 * EDGE + 1
    solid = w
    if look in P:
        p, (px, py) = P[look], A['looks'][look]['paint_at']
        r = np.clip(np.arange(y - EDGE, y + 256 + EDGE + 1) - py, 0, p.shape[0] - 1)
        c = np.clip(np.arange(x - EDGE, x + 256 + EDGE + 1) - px, 0, p.shape[1] - 1)
        w = np.ascontiguousarray(p[r[0]:r[-1] + 1, c[0]:c[-1] + 1][np.ix_(r - r[0], c - c[0])])
        if look == 'town':
            w = earth_for_sand(w, z, x + 128 > -11500 and y + 128 < 11000)
        solid = np.zeros_like(w)
        solid[..., 3] = 255
        solid[..., 0][w[..., 0].astype(int) + (w[..., 1].astype(int) if look == 'town' else 0) > 127] = 255
        solid = np.ascontiguousarray(solid)
    z = np.ascontiguousarray(z, '<f4')
    S, V = MK[look].body(name, 'slod2', x, y, 256, 256, (z.ctypes.data, w.ctypes.data, n, n, x - EDGE, y - EDGE))
    S = bytearray(S)
    if look not in P:
        V = with_paint_of(was, S, V, MK[look].at)
    LL.embed(S, bytearray(G.solid(z, solid, 256, EDGE, A['mine'])))
    S[struct.unpack_from('<Q', S, 8)[0] - G.S0 + 8] = 1 if len(S) <= 65536 else 2
    data = MK[look].file([(name, (S, V))], True)
    if was == data or A.get('dry'):
        return name, was != data, look
    kept = os.path.join(A['keep_in'], name + '.zdr')
    if not os.path.exists(kept):
        shutil.copy2(path, kept)
    with open(path + '.tmp', 'wb') as f:
        f.write(data)
    os.replace(path + '.tmp', path)
    return name, True, look


def types(a):
    """the list of tiles again, with their new boxes"""
    sys.path.insert(0, a['vise'] + '/stream-prop')
    import convert_ls_rage9 as C
    import ls_land as LL
    import map_types
    rows = []
    for p in json.load(open(a['list']))['props']:
        b = open(os.path.join(a['stream'], p['name'] + '.zdr'), 'rb').read(128)
        rows.append((p['name'], struct.unpack_from('<3f', b, 16 + 0x30), struct.unpack_from('<3f', b, 16 + 0x40), LL.TRY[0]))
    data = C.archetypes(map_types, open(a['donor_typ'], 'rb').read(), 'prop_am_camera_action_01a', rows, 6000.0)
    path = os.path.join(a['stream'], 'ls_land.ztyp')
    if not os.path.exists(os.path.join(a['keep_in'], 'ls_land.ztyp')):
        shutil.copy2(path, a['keep_in'])
    with open(path + '.tmp', 'wb') as f:
        f.write(data)
    os.replace(path + '.tmp', path)


def main(settings, *only):
    t0 = time.time()
    a = json.load(open(settings))
    os.makedirs(a['keep_in'], exist_ok=True)
    jobs = []
    for p in json.load(open(a['list']))['props']:
        n, x, y = p['name'], p['x'], p['y']
        if n[7] in 'dn' and (not only or n in only):
            jobs.append((n, round(x) - 128, round(y) - 128))
    with ProcessPoolExecutor(6, initializer=start, initargs=(a,)) as ex:
        made = list(ex.map(tile, jobs, chunksize=4))
    if not a.get('dry'):
        types(a)
    looks = collections.Counter((k, 'differs' if m else 'same') for _, m, k in made)
    print(len(jobs), 'tiles,', dict(looks), sum(m for _, m, _ in made), 'differ', '(nothing written)' if a.get('dry') else 'and are written', round(time.time() - t0), 's')
    return made


if __name__ == '__main__':
    main(*sys.argv[1:])

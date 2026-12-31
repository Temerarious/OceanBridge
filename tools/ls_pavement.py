"""Two repairs on finished models: pavements that wear rough wall plaster get plain concrete, and road patches that sank under their road come up again.

usage: ls_pavement.py <mods/stream/addon> <plugins/.../addons> <folder with lay_z.npy, lay_m.npy> <VISE scripts> <leonida materials.json> <keep the old files in> [write]"""
import collections
import json
import os
import shutil
import struct
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
SPECULAR, BUMP, DETAIL = 0xC6F46E79, 0x1E77BF4C, 0x739E3D0D
PLASTER, CONCRETE = 0xDBC87813BF2985D3, 76       # the wall picture; the number of the plain concrete among the native materials
PAVED = (1, 2, 3, 4, 5, 6, 7, 11, 15, 181)
SUNK = {'lsc_46_12_02': (0xFFFB998A1BE1A916,)}   # model: pictures of the parts that lie too low (measured against the collision)


def outdoors(p, layers, mats):
    """share of points that lie on a paved surface with nothing over them"""
    gap = np.abs(layers - p[:, None])
    k = gap.argmin(1)
    i = np.arange(len(p))
    roof = ((layers > p[:, None] + 1.0) & (layers < 1e8)).any(1)
    return float(((gap[i, k] < .2) & np.isin(mats[i, k], PAVED) & ~roof).mean())


def lift(x, y, gap):
    """how far each point has to come up: a plane through the measured gaps, so that a slope stays a slope"""
    a = np.stack([x, y, np.ones(len(x))], 1)
    fit = np.linalg.lstsq(a, gap, rcond=None)[0]
    return lambda u, v: np.stack([u, v, np.ones(len(u))], 1) @ fit


def raise_part(r, g, up):
    """moves the points of one part up, in its packed form"""
    import ls_drawn as D
    at, off = g.vb.data, next(o for s, o, _, _ in g.slots if s == 0)
    n = D._vertices(g)
    p = D.positions(bytes(r.gfx), at, n, off)
    if struct.unpack_from('<I', r.gfx, at + 108)[0] != 0:
        raise ValueError('the height is not where it should be')
    z = p[:, 2] + up(p[:, 0], p[:, 1])
    lo, scale = float(z.min()), max(float(np.ptp(z)) / 0xFFFFFF, 1e-9)
    code = np.clip(np.rint((z - lo) / scale), 0, 0xFFFFFF).astype(np.uint64)
    v = np.frombuffer(bytes(r.gfx[at + off:at + off + 8 * n]), '<u8')
    v = (v & ~np.uint64(0xFFFFFF00)) | code << np.uint64(8)
    r.gfx[at + off:at + off + 8 * n] = v.astype('<u8').tobytes()
    struct.pack_into('<f', r.gfx, at + 96, lo)
    struct.pack_into('<f', r.gfx, at + 112, scale)
    ib, groups = g.ib.data, struct.unpack_from('<I', r.gfx, g.ib.data)[0] & 0x7FFFFFFF
    step = int(round(float(np.median(z - p[:, 2])) * 16))        # the middle of each group of triangles, in 1/16 m
    for i in range(groups):
        o = ib + 12 + 16 * i + 12
        w = struct.unpack_from('<I', r.gfx, o)[0]
        struct.pack_into('<I', r.gfx, o, w & ~0xFFF | (w & 0xFFF) + step & 0xFFF)


def start(vise, lists, layers, stream, keep, new, write):
    global DW, ZDR, P, LZ, LM, STREAM, KEEP, NEW, WRITE
    import ls_rage9 as L
    DW, ZDR = L.tools(vise)
    import rhash
    P = {}
    for f in ('10_ls_city', '11_ls_rest'):
        for p in json.load(open(f'{lists}/{f}.json'))['props']:
            if p['name'][:3] in ('lsc', 'lse'):
                P[p['name']] = P[rhash.joaat(p['name'])] = p
    LZ, LM = (np.load(f'{layers}/{n}.npy', mmap_mode='r') for n in ('lay_z', 'lay_m'))
    STREAM, KEEP, NEW, WRITE = stream, keep, new, write


def one(name):
    import ls_clear_ground as C
    import ls_drawn as D
    path = f'{STREAM}/{name}'
    raw = open(path, 'rb').read()
    if struct.pack('<Q', PLASTER) not in raw and not any(struct.pack('<Q', h) in raw for v in SUNK.values() for h in v):
        return []
    size = struct.unpack_from('<I', raw, 8)[0] & 0x7FFFFFF0
    r = ZDR.Resource(raw[16:], size)
    if name.endswith('.zdd'):
        a, h = r.sp(0x30), r.sp(0x20)
        todo = [(ZDR.u32(r.sys, h + 4 * i), r.sp(a + 8 * i)) for i in range(struct.unpack_from('<H', r.sys, 0x38)[0])]
    else:
        todo = [(os.path.basename(name)[:-4], 0)]
    did = []
    for key, at in todo:
        p = P.get(key)
        if p is None:
            continue
        d = ZDR.Drawable(r, at)
        shaders = r.sp(d.group + 16)
        for m in next((l for l in d.lods if l), []):
            for g, s in zip(m.geometries, m.shaders):
                here = r.sp(shaders + 8 * s)
                rec = DW.texture_records(r, here)
                pic = ZDR.u64(r.sys, rec[D.DIFFUSE] + 8) if rec.get(D.DIFFUSE) is not None else 0
                sunk = pic in SUNK.get(p['name'], ())
                if not sunk and pic != PLASTER or r.sys[here + 0x39]:
                    continue
                t = D.corners(bytes(r.gfx[g.ib.data:g.ib.data + g.ib.count * g.ib.stride]))
                if len(t) < 2:
                    continue
                t = D.positions(bytes(r.gfx), g.vb.data, D._vertices(g), next(o for q, o, _, _ in g.slots if q == 0))[t].astype(float)
                area = lambda t: float(np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum() / 2)
                f = C.level(t)
                if not len(f) or not sunk and area(f) < .7 * area(t):
                    continue
                q = C.points(f, 1.0)
                c, w = np.rint(q[:, 0] + p['x'] + 14946).astype(int), np.rint(q[:, 1] + p['y'] - 4994).astype(int)
                ok = (c >= 0) & (w >= 0) & (c < LZ.shape[1]) & (w < LZ.shape[0])
                if not ok.any():
                    continue
                q, c, w = q[ok], c[ok], w[ok]
                box = np.s_[w.min():w.max() + 1, c.min():c.max() + 1]
                lz, lm = np.asarray(LZ[box])[w - w.min(), c - c.min()], np.asarray(LM[box])[w - w.min(), c - c.min()]
                high = q[:, 2] + p['z']
                if sunk:
                    gap = (lz - high[:, None])[np.arange(len(q)), np.abs(lz - high[:, None]).argmin(1)]
                    ok = np.abs(gap - np.median(gap)) < .5
                    if np.median(gap) < .2:                       # done already
                        continue
                    raise_part(r, g, lift(q[ok, 0], q[ok, 1], gap[ok]))
                    did.append(('lifted', p['name'], round(area(f)), round(float(np.median(gap)), 2)))
                elif outdoors(high, lz, lm) >= .6:
                    for slot, k in ((D.DIFFUSE, 'dif'), (BUMP, 'bump'), (DETAIL, 'detail')):
                        if rec.get(slot) is not None:
                            struct.pack_into('<Q', r.sys, rec[slot] + 8, NEW[k][0])
                            struct.pack_into('<I', r.sys, rec[slot] - 8, NEW[k][1])
                    did.append(('concrete', p['name'], round(area(f)), 0))
    if did and WRITE:
        kept = f'{KEEP}/{name}'
        os.makedirs(os.path.dirname(kept), exist_ok=True)
        if not os.path.exists(kept):
            shutil.copy2(path, kept)
        with open(path + '.tmp', 'wb') as f:
            f.write(raw[:16] + bytes(r.sys) + bytes(r.gfx))
        assert os.path.getsize(path + '.tmp') == len(raw)
        os.replace(path + '.tmp', path)
    return did


def main(stream, lists, layers, vise, materials, keep, write=''):
    m = json.load(open(materials))[CONCRETE]
    names = [f'{d}/{f}' for d in ('lscity', 'lsrest') for f in sorted(os.listdir(f'{stream}/{d}')) if f.endswith(('.zdr', '.zdd'))]
    with ProcessPoolExecutor(6, initializer=start, initargs=(vise, lists, layers, stream, keep, {k: m[k] for k in ('dif', 'bump', 'detail')}, write == 'write')) as ex:
        did = [d for r in ex.map(one, names, chunksize=16) for d in r]
    n = collections.Counter(d[0] for d in did)
    print(dict(n), 'concrete m2', sum(d[2] for d in did if d[0] == 'concrete'), [d for d in did if d[0] == 'lifted'], 'written' if write == 'write' else 'nothing written')


if __name__ == '__main__':
    main(*sys.argv[1:])

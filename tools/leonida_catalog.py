"""Leonida's own building materials, learnt from how its stock models use them.

usage: leonida_catalog.py <VISE scripts> <out json> <folder with stock .#dr> ...
Each row: the four pictures that go together, the settings of the paint, how many models use it, how many metres one picture covers
and how often it repeats on a surface (a picture that never repeats is a sheet of parts, not a wall)."""
import collections
import json
import os
import struct
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def start(v):
    global L, DW, ZDR
    import ls_rage9 as L
    DW, ZDR = L.tools(v)


def surface(r, g):
    """metres per picture and repeats of one part, or None"""
    sl = {s: (off, size, enc) for s, off, size, enc in g.slots}
    vb = r.gfx[g.vb.data:g.vb.data + g.vb.count * 4]
    if 0 not in sl or 28 not in sl or sl[0][1] != 8:
        return None
    end = min(o for o, _, _ in sl.values() if o > sl[0][0]) if any(o > sl[0][0] for o, _, _ in sl.values()) else len(vb)
    n = min((end - sl[0][0]) // 8, 60000)
    o, size, enc = sl[28]
    n = min(n, (len(vb) - o) // size)
    if n < 3:
        return None
    a = np.frombuffer(vb, '<u8', n, sl[0][0])
    lo, sc = np.frombuffer(vb, '<f4', 3, 96), np.frombuffer(vb, '<f4', 3, 112)
    z, y, x = (a >> np.uint64(8)) & 0xFFFFFF, (a & 0xFF) | ((a >> np.uint64(32)) & 0xFFFF) << np.uint64(8), a >> np.uint64(48)
    P = np.stack([x * float(sc[2]) + lo[2], y * float(sc[1]) + lo[1], z * float(sc[0]) + lo[0]], 1)
    if enc == 38 and size == 4:
        T = np.frombuffer(vb, '<i2', 2 * n, o).reshape(-1, 2) / 32767 * 4.0
    elif enc == 16 and size == 8:
        T = np.frombuffer(vb, '<f4', 2 * n, o).reshape(-1, 2).astype(float)
    else:
        return None
    ib = r.gfx[g.ib.data:g.ib.data + g.ib.count * 4]
    d = np.linalg.norm(P[1:] - P[:-1], axis=1)              # neighbours in the list are mostly neighbours on the surface
    u = np.linalg.norm(T[1:] - T[:-1], axis=1)
    ok = (d > .05) & (d < 30) & (u > .01) & np.isfinite(u)
    if ok.sum() < 3:
        return None
    return float(np.median(d[ok] / u[ok])), float(np.ptp(T, axis=0).max()), float(np.prod(np.sort(np.ptp(P, axis=0))[1:]))


def one(p):
    try:
        b = open(p, 'rb').read()
        r = ZDR.Resource(b, len(b))
        r.gfx = bytearray(len(b))
        d = ZDR.Drawable(r)
        sl = r.sp(d.group + 16)
        want = {}
        for i, n in enumerate(d.shader_names):
            if n != L.BUILDING_SHADER:
                continue
            at = r.sp(sl + i * 8)
            t = DW.texture_records(r, at)
            if t.get(L.TINT) is not None or any(t.get(k) is None for k in (L.DIFFUSE, L.SPECULAR, L.BUMP, L.DETAIL)):
                continue
            q = tuple((ZDR.u64(r.sys, t[k] + 8), ZDR.u32(r.sys, t[k] - 8)) for k in (L.DIFFUSE, L.SPECULAR, L.BUMP, L.DETAIL))
            c = r.sp(at + 8) + L.CONST_AT
            want[i] = q, bytes(r.sys[c:c + L.CONST_LEN]).hex(), int(r.sys[at + 0x39])
        if not want:
            return []
        out = {i: [*v, None] for i, v in want.items()}
        try:
            ss = L.system_size(b, ZDR)
            r = ZDR.Resource(b, ss)
            d = ZDR.Drawable(r)
            m = [l for l in d.lods if l][0]
            for mm in m:
                for s, g in zip(mm.shaders, mm.geometries):
                    if s in out:
                        k = surface(r, g)
                        if k and (out[s][3] is None or k[2] > out[s][3][2]):
                            out[s][3] = k
        except Exception:
            pass
        return [(os.path.basename(p)[:-4], *v) for v in out.values()]
    except Exception:
        return []


if __name__ == '__main__':
    t0 = time.time()
    files = {}
    for f in sys.argv[3:]:
        for d, _, n in os.walk(f):
            files.update({x: os.path.join(d, x) for x in n if x.endswith('.#dr')})
    rows = collections.defaultdict(lambda: dict(models=[], consts=collections.Counter(), scale=[], repeat=[], area=0.0))
    with ProcessPoolExecutor(8, initializer=start, initargs=(sys.argv[1],)) as ex:
        for out in ex.map(one, files.values(), chunksize=16):
            for name, q, c, kind, s in out:
                e = rows[q, kind]
                e['models'].append(name)
                e['consts'][c] += 1
                if s:
                    e['scale'].append(s[0]); e['repeat'].append(s[1]); e['area'] += s[2]
    J = [dict(dif=q[0], spec=q[1], bump=q[2], detail=q[3], kind=k, uses=len(e['models']), models=sorted(set(e['models']))[:6], consts=e['consts'].most_common(1)[0][0],
              metres=float(np.median(e['scale'])) if e['scale'] else None, repeat=float(np.median(e['repeat'])) if e['repeat'] else None, area=e['area']) for (q, k), e in rows.items()]
    J.sort(key=lambda j: -j['uses'])
    json.dump(J, open(sys.argv[2], 'w'))
    print(len(files), 'models', len(J), 'materials', sum(j['kind'] == 0 for j in J), 'opaque', sum(j['kind'] == 0 and (j['repeat'] or 0) > 1.3 for j in J), 'opaque and repeating', len({j['dif'][0] for j in J}), 'colour pictures', len({j['consts'] for j in J}), 'settings', round(time.time() - t0, 1), 's')
    r = np.array([j['metres'] for j in J if j['metres'] and j['kind'] == 0 and (j['repeat'] or 0) > 1.3])
    print('metres per picture', np.percentile(r, [5, 25, 50, 75, 95]).round(2) if len(r) else None)

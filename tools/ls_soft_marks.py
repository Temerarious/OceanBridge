"""Stains and tyre marks on the road fade out softly in their pictures, but were built as cut-outs: blobs with hard edges.
Gives those parts a shader that blends, which every model has to spare: the part swaps places with an empty one.

usage: ls_soft_marks.py <mods/stream/addon> <VISE scripts> <table of own pictures: name -> [number, ...]> <keep the old files in> [write] [only names that start with this, ...]"""
import collections
import json
import os
import re
import shutil
import struct
import sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
SOFT = re.compile(r'roadmarkings05_a$|parking_splats|oilstain|waterstains|gndstains|road_stain|puddle', re.I)
BLEND = (0xE0B4C573,)                                         # takes the same corners as the building shader; its sister 0xD41DDCC3 cuts hard or shows nothing
CUT, MIXED = 3, 2                                              # how a shader is drawn (its byte 0x39)


def swaps(parts, blend):
    """parts: [(shader number, kind, draw mode, triangles, soft?)] -> [(part, empty part)]"""
    free = [i for b in blend for i, (_, kind, mode, n, _) in enumerate(parts) if kind == b and mode == MIXED and n <= 1]
    want = [i for i, (_, _, mode, n, soft) in enumerate(parts) if soft and mode == CUT and n > 1]
    return list(zip(want, free))


def start(vise, pictures, stream, keep, write):
    global DW, ZDR, NAMES, STREAM, KEEP, WRITE
    import ls_rage9 as L
    DW, ZDR = L.tools(vise)
    NAMES = {v[0] for k, v in json.load(open(pictures)).items() if k.startswith('a_') and SOFT.search(k)}
    STREAM, KEEP, WRITE = stream, keep, write


def one(name):
    import ls_drawn as D
    path = f'{STREAM}/{name}'
    raw = open(path, 'rb').read()
    if not any(struct.pack('<Q', k) in raw for k in NAMES):
        return 0, 0
    r = ZDR.Resource(raw[16:], struct.unpack_from('<I', raw, 8)[0] & 0x7FFFFFF0)
    at = [r.sp(r.sp(0x30) + 8 * i) for i in range(struct.unpack_from('<H', r.sys, 0x38)[0])] if name.endswith('.zdd') else [0]
    done = left = 0
    for p in at:
        d = ZDR.Drawable(r, p)
        shaders = r.sp(d.group + 16)
        for m in (m for l in d.lods if l for m in l):
            parts, recs = [], []
            for g, s in zip(m.geometries, m.shaders):
                h = r.sp(shaders + 8 * s)
                rec = DW.texture_records(r, h)
                pic = ZDR.u64(r.sys, rec[D.DIFFUSE] + 8) if rec.get(D.DIFFUSE) is not None else 0
                parts.append((s, d.shader_names[s], r.sys[h + 0x39], struct.unpack_from('<I', r.gfx, g.ib.data + 4)[0], pic in NAMES))
                recs.append(rec.get(D.DIFFUSE))
            todo = swaps(parts, BLEND)
            left += sum(q[4] and q[2] == CUT and q[3] > 1 for q in parts) - len(todo)
            table = r.sp(m.at + 32)
            for a, b in todo:
                if m.geometries[a].slots and [s[0] for s in m.geometries[a].slots] != [s[0] for s in m.geometries[b].slots]:
                    left += 1
                    continue
                struct.pack_into('<H', r.sys, table + 2 * a, parts[b][0])
                struct.pack_into('<H', r.sys, table + 2 * b, parts[a][0])
                r.sys[recs[b] + 8:recs[b] + 16] = r.sys[recs[a] + 8:recs[a] + 16]
                r.sys[recs[b] - 8:recs[b] - 4] = r.sys[recs[a] - 8:recs[a] - 4]
                done += 1
    if done and WRITE:
        kept = f'{KEEP}/{name}'
        os.makedirs(os.path.dirname(kept), exist_ok=True)
        if not os.path.exists(kept):
            shutil.copy2(path, kept)
        with open(path + '.tmp', 'wb') as f:
            f.write(raw[:16] + bytes(r.sys) + bytes(r.gfx))
        assert os.path.getsize(path + '.tmp') == len(raw)
        os.replace(path + '.tmp', path)
    return done, left


def main(stream, vise, pictures, keep, *more):
    write, only = 'write' in more, tuple(m for m in more if m != 'write')
    names = [f'{d}/{f}' for d in ('lscity', 'lsrest') for f in sorted(os.listdir(f'{stream}/{d}')) if f.endswith(('.zdr', '.zdd')) and (not only or f.startswith(only))]
    n = collections.Counter()
    with ProcessPoolExecutor(6, initializer=start, initargs=(vise, pictures, stream, keep, write)) as ex:
        for done, left in ex.map(one, names, chunksize=16):
            n['files'] += done > 0
            n['parts'] += done
            n['no room'] += left
    print(dict(n), 'written' if write else 'nothing written')


if __name__ == '__main__':
    main(*sys.argv[1:])

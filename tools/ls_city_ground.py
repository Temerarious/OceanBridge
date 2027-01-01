"""Gives lawns and beaches of the city that carry wall plaster or bare soil the native grass and sand of the countryside, in their old colour.

The first conversion had no kind for them, so golf courses and the wet beach became cream plaster and many lawns brown soil.
The parts keep their shape and their layout where it bends; flat parts are laid out by metres like the walls (ls_wall_kinds.py).

usage: ls_city_ground.py <folder of pieces> <matches.pkl> <leonida materials.json> <VISE scripts> <folder with the old pictures> <keep the old files in> [write] [old] [before=<folder>,<folder>]
old: also parts that still show a picture of the old map, or that this tool painted before
before: the files as they were when the matches were made, where parts were emptied since; the first folder that has a file counts"""
import collections
import glob
import json
import os
import pickle
import re
import shutil
import struct
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ls_wall_kinds as W  # noqa: E402

FROM = 153, 42                                  # the plaster and the soil; with "old" also pictures of the old map, and what this tool painted before
COMMON = {W.GRAIN: (0x59932052CC65CBEE, 0xB2307B84)}
NATIVE = {'grass': ({W.DIFFUSE: (0x5F4F90797712B5D3, 0x2E216FF3), W.SHINE: (0x3E0C09BC3C53E997, 0x66044D9A), W.BUMP: (0x8789371C91F6BDE8, 0x184FB0DE), **COMMON}, (116, 119, 79)),      # as it looks in the game: greener than the mean of its picture (128, 116, 65)
          'scrub': ({W.DIFFUSE: (0x2677B523704E9EFA, 0x7F95A5BF), W.SHINE: (0xD68238F72B4F4AEF, 0xCF0D2115), W.BUMP: (0x0A5F23FF9E3D67E9, 0x981D0BAB), **COMMON}, (171, 158, 125)),
          'sand': ({W.DIFFUSE: (0x1DE9B2B6FDED084B, 0x9E4B4976), W.SHINE: (0xD68238F72B4F4AEF, 0xCF0D2115), W.BUMP: (0x859FD77D81EC1D56, 0x3450E71F), **COMMON}, (190, 162, 131))}
METRES = 4.0
GRASS = re.compile(r'hffur|grass(?!shale)|lawn(?!ing)|turf(?!tile)')
SAND = re.compile(r'beachhard|bchsand|im_ground_sand|sandmoss')
SCRUB = re.compile(r'grass_?dirt|grassrock|grassarea|dirtgrass|bushgrass|wetlandsgrass')      # more earth than lawn
STRIPED = re.compile(r'im_grass11(_lod)?$')     # mown fairways
LIGHT = {'grass': (.085, .13), 'scrub': (.10, .16), 'sand': (.16, .55)}      # how bright such ground is by day (linear): the old lawns were nearly black or nearly white
CLEAR = .6                                      # a part counts when its old pictures of one kind hold this much of it


def ground_kind(name):
    if STRIPED.search(name):
        return None
    return 'scrub' if SCRUB.search(name) else 'grass' if GRASS.search(name) else 'sand' if SAND.search(name) else None


def tint(old, kind):
    """what the native picture is multiplied with to get the old colour at a brightness such ground has; it only darkens"""
    return shade(W.linear(old), kind)


def shade(c, kind):
    """the same for a linear colour"""
    low, high = LIGHT[kind]
    c = c * np.clip(c @ [.21, .72, .07], low, high) / max(c @ [.21, .72, .07], 1e-4)
    return np.clip(c / np.maximum(W.linear(NATIVE[kind][1]), .003), .02, 1.0)


def start(folder, matches, mats, vise, pictures, before='', old=False):
    global OLD, OURS, BEFORE, FOLDER, FILES, BY, PICTURES, COLOURS, ZDR, DW, D
    import ls_drawn as D
    import ls_rage9 as L
    DW, ZDR = L.tools(vise)
    FOLDER, FILES = folder, pickle.load(open(matches, 'rb'))['files']
    BY = {m['dif'][0]: i for i, m in enumerate(json.load(open(mats)))}
    OLD, OURS = old, {v[0][W.DIFFUSE][0] for v in NATIVE.values()}
    PICTURES, COLOURS, BEFORE = pictures, {}, [b for b in before.split(',') if b]


def wanted(picture):
    return BY.get(picture) in FROM or OLD and (picture in OURS or picture not in BY)


def colour(name):
    """the mean of the old picture"""
    if name not in COLOURS:
        from PIL import Image
        f = glob.glob(f'{PICTURES}/*/{glob.escape(name)}.png')
        a = np.asarray(Image.open(f[0]).convert('RGBA').resize((64, 64)), float).reshape(-1, 4) if f else None
        COLOURS[name] = None if a is None else a[:, :3].mean(0)
    return COLOURS[name]


def one(f):
    done, raw = collections.Counter(), open(f'{FOLDER}/{f}', 'rb').read()
    r = ZDR.Resource(raw[16:], struct.unpack_from('<I', raw, 8)[0] & 0x7FFFFFF0)
    gfx, was = bytearray(r.gfx), r.gfx
    for b in BEFORE:                                          # the file as it was when the matches were made
        if os.path.exists(f'{b}/{f}'):
            old = open(f'{b}/{f}', 'rb').read()
            if len(old) != len(raw):
                raise ValueError(f'{f}: {b} has another file')
            was = ZDR.Resource(old[16:], struct.unpack_from('<I', old, 8)[0] & 0x7FFFFFF0).gfx
            break
    heads = [r.sp(r.sp(0x30) + 8 * i) for i in range(struct.unpack_from('<H', r.sys, 0x38)[0])] if f.endswith('.zdd') else [0]
    for p, (place, parts) in zip(heads, FILES[f]):
        if place is None:
            continue
        parts, d = iter(parts), ZDR.Drawable(r, p)
        shaders, seen = r.sp(d.group + 16), {}
        for m in next((x for x in d.lods if x), []):
            for g, s in zip(m.geometries, m.shaders):
                seen.setdefault(s, []).append(g)
        for m in next((x for x in d.lods if x), []):
            for g, s in zip(m.geometries, m.shaders):
                t = D.corners(bytes(r.gfx[g.ib.data:g.ib.data + g.ib.count * g.ib.stride]))
                pos = next((x[1] for x in g.slots if x[0] == 0), None)
                if pos is None or len(t) < 2 and len(D.corners(bytes(was[g.ib.data:g.ib.data + g.ib.count * g.ib.stride]))) < 2:
                    continue
                picture, old, _ = next(parts)
                if len(t) < 2:
                    continue                                  # emptied since
                h = r.sp(shaders + 8 * s)
                rec = DW.texture_records(r, h)
                if d.shader_names[s] != W.SHADER or not old or any(rec.get(k) is None for k in NATIVE['grass'][0]):
                    continue
                if ZDR.u64(r.sys, rec[W.DIFFUSE] + 8) != picture:
                    raise ValueError(f'{f}: the matches are older than the file')
                share = collections.Counter()
                for (_, n), v in old.items():
                    share[ground_kind(n)] += v
                kind, most = share.most_common(1)[0]
                if not wanted(picture) or r.sys[h + 0x39] or kind is None or most < CLEAR * sum(old.values()):
                    continue
                if len(seen[s]) > 1:
                    done['shared material, left', '', 0] += most
                    continue
                name = max((n for _, n in old if ground_kind(n) == kind), key=lambda n: sum(v for (_, q), v in old.items() if q == n))
                want = colour(name)
                if want is None:
                    done['no old picture, left', name, 0] += most
                    continue
                records = NATIVE[kind][0]
                for k, (own, short) in records.items():
                    struct.pack_into('<Q', r.sys, rec[k] + 8, own)
                    struct.pack_into('<I', r.sys, rec[k] - 8, short)
                at = r.sp(h + 8) + 8
                q = list(struct.unpack_from('<60f', r.sys, at))
                q[3], q[44:48], q[39], q[40:43] = .6, [.65, .85, 20.0, 20.0], 1.0, tint(want, kind).tolist()
                struct.pack_into('<60f', r.sys, at, *q)
                slot = next((x for x in g.slots if x[0] == 28), None)
                if slot and slot[3] == 38 and slot[2] == 4:
                    n, here = D._vertices(g), g.vb.data + slot[1]
                    uv = np.frombuffer(r.gfx, '<i2', 2 * n, here).reshape(-1, 2) / 32767 * 4
                    uv = W.laid_out(D.positions(r.gfx, g.vb.data, n, pos) + place, t, uv, METRES)[0]
                    gfx[here:here + 4 * n] = np.clip(np.rint(uv / 4 * 32767), -32767, 32767).astype('<i2').tobytes()
                done[kind, name, BY.get(picture, 'ours' if picture in OURS else 'old')] += most
    return f, done, raw[:16] + bytes(r.sys) + bytes(gfx)


def main(folder, matches, mats, vise, pictures, keep, *more):
    args = folder, matches, mats, vise, pictures, next((m[7:] for m in more if m.startswith('before=')), ''), 'old' in more
    start(*args)
    files = sorted(f for f, g in FILES.items() if os.path.exists(f'{folder}/{f}') and any(wanted(k) and any(ground_kind(n) for _, n in w) for _, rows in g for k, w, _ in rows))
    total, changed = collections.Counter(), 0
    with ProcessPoolExecutor(5, initializer=start, initargs=args) as ex:
        for f, done, new in ex.map(one, files, chunksize=2):
            total.update(done)
            if not any(k[0] in NATIVE for k in done):
                continue
            changed += 1
            if 'write' in more:
                path, old = f'{folder}/{f}', f'{keep}/{f}'
                if os.path.getsize(path) != len(new):
                    raise ValueError(f + ' changed its length')
                if not os.path.exists(old):
                    os.makedirs(keep, exist_ok=True)
                    shutil.copy2(path, old)
                with open(path + '.tmp', 'wb') as o:
                    o.write(new)
                os.replace(path + '.tmp', path)
    for k, v in total.most_common():
        print(k, round(v), 'm2')
    print(len(files), 'files looked at,', changed, 'changed')


if __name__ == '__main__':
    main(*sys.argv[1:])

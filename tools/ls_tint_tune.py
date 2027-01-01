"""Corrects the tints of lawns and rock on a finished map, after ls_tint_on.py made them show.

Lawns came out emerald green, since the native grass is greener in the game than its picture, and some were nearly black.
Rock had the brightness of the old map among ground with the brightness of the new one, and looked like black patches.
The rules are those of ls_city_ground.py and ls_rocks.py, which make new pieces right from the start.

usage: ls_tint_tune.py <vise scripts> <rocks.json> <undo.json> [write | undo] <folder> [<folder> ...]
Only the three tint numbers change, in place. Files that are in undo.json already are left alone, so nothing is corrected twice."""
import glob
import json
import os
import struct
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ls_city_ground as G
from ls_rocks import lifted, tint
from ls_tint_fit import put
from ls_tint_on import save
from ls_wall_kinds import DIFFUSE, linear

GRASS_WAS = 128, 116, 65                # what the lawns' tints were worked out with


def better(picture, now, rocks):
    """the corrected tint, or None"""
    now = np.asarray(now, float)
    for kind in ('grass', 'scrub'):
        if picture == G.NATIVE[kind][0][DIFFUSE][0]:
            if np.ptp(now) < .02:       # the countryside's plain grey
                return None
            new = G.shade(now * linear(GRASS_WAS if kind == 'grass' else G.NATIVE[kind][1]), kind)
            break
    else:
        if picture not in rocks:
            return None
        new = np.array(tint(lifted(now * linear(rocks[picture])), rocks[picture]))
    return new.tolist() if np.abs(new - now).max() > .01 else None


def start(vise, rocks):
    global DW, ZDR, L, ROCKS
    import ls_rage9 as L
    DW, ZDR = L.tools(vise)
    ROCKS = rocks


def one(f):
    raw = open(f, 'rb').read()
    r = ZDR.Resource(raw[16:], struct.unpack_from('<I', raw, 8)[0] & 0x7FFFFFF0)
    out = {}
    for p in [r.sp(r.sp(0x30) + 8 * i) for i in range(struct.unpack_from('<H', r.sys, 0x38)[0])] if f.endswith('.zdd') else [0]:
        d = ZDR.Drawable(r, p)
        shaders = r.sp(d.group + 16)
        for s, name in enumerate(d.shader_names):
            h = r.sp(shaders + 8 * s)
            if name != L.BUILDING_SHADER or r.sys[h + 0x39]:
                continue
            at, rec = r.sp(h + 8) + L.CONST_AT + 39 * 4, DW.texture_records(r, h).get(DIFFUSE)
            on, *now = struct.unpack_from('<4f', r.sys, at)
            new = better(ZDR.u64(r.sys, rec + 8), now, ROCKS) if on and rec is not None else None
            if new:
                out[16 + at + 4] = (now, new)
    return f, out


def main(vise, rocks, undo, *rest):
    do = rest[0] if rest and rest[0] in ('write', 'undo') else ''
    folders = rest[1:] if do else rest
    key = lambda f: '/'.join(f.split('/')[-2:])
    old = json.load(open(undo)) if os.path.exists(undo) else {}
    files = [f.replace('\\', '/') for d in folders for f in sorted(glob.glob(d + '/*.zd[rd]'))]
    if do == 'undo':
        todo = [f for f in files if key(f) in old]
        for f in todo:
            put(f, old.pop(key(f)))
        save(undo, old)
        return print(len(todo), 'files put back')
    means = {m['dif'][0]: m['mean'] for kind in json.load(open(rocks)).values() for m in kind}
    with ProcessPoolExecutor(6, initializer=start, initargs=(vise, means)) as ex:
        found = [x for x in ex.map(one, [f for f in files if key(f) not in old], chunksize=24) if x[1]]
    print(len(files), 'files,', len(found), do or 'would change', '-', sum(len(x[1]) for x in found), 'tints')
    if do:
        old.update({key(f): [[at, v[0]] for at, v in places.items()] for f, places in found})
        save(undo, old)                 # before the first file changes
        for f, places in found:
            put(f, [(at, v[1]) for at, v in places.items()])


if __name__ == '__main__':
    main(*sys.argv[1:])

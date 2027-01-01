"""Corrects tints that would make a surface much darker than it was on the old map. To be run before ls_tint_on.py makes the tints show.
Some were worked out as if the picture below were white; a dark gravel roof would turn black.

usage: ls_tint_fit.py <folder of pieces> <matches.pkl> <materials.json> <vise scripts> <undo.json> [write | undo]
matches: the record of what each part was made of. materials.json: the game's own materials with the mean colour of their pictures.
Only the three tint numbers change, in place, and only while the switch (number 39) is off. undo.json keeps the old ones."""
import collections
import json
import os
import pickle
import struct
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ls_rocks import CLEAR, tint
from ls_tint_on import save
from ls_wall_kinds import linear

LIGHT = np.array([.21, .72, .07])
TOO_DARK = .5                           # shown with less than this share of its old brightness


def better(want, mean, now):
    """the right tint for a picture with this mean colour where the present one is far too dark, otherwise None"""
    if (linear(mean) * now) @ LIGHT >= TOO_DARK * (np.asarray(want) @ LIGHT):
        return None
    new = tint(want, mean)
    return new if (linear(mean) * new) @ LIGHT > 1.1 * ((linear(mean) * now) @ LIGHT) else None


def start(folder, matches, mats, vise):
    global DW, ZDR, D, L, FOLDER, MATCH, MEAN
    import ls_drawn as D
    import ls_rage9 as L
    DW, ZDR = L.tools(vise)
    FOLDER, MATCH = folder, pickle.load(open(matches, 'rb'))
    MEAN = {m['dif'][0]: m['mean'] for m in json.load(open(mats)) if m.get('mean')}


def one(f):
    """{place in the file: (old tint, new tint)} and the area that gets lighter"""
    raw = open(f'{FOLDER}/{f}', 'rb').read()
    r = ZDR.Resource(raw[16:], struct.unpack_from('<I', raw, 8)[0] & 0x7FFFFFF0)
    ptr = [r.sp(r.sp(0x30) + 8 * i) for i in range(struct.unpack_from('<H', r.sys, 0x38)[0])] if f.endswith('.zdd') else [0]
    if len(ptr) != len(MATCH['files'][f]):
        return f, {}, 0
    want = collections.defaultdict(lambda: [np.zeros(3), 0., 0])        # a material may be used by several parts
    for p, (_, parts) in zip(ptr, MATCH['files'][f]):
        parts, d = iter(parts), ZDR.Drawable(r, p)
        shaders = r.sp(d.group + 16)
        for m in next((x for x in d.lods if x), []):
            for g, s in zip(m.geometries, m.shaders):
                if all(slot != 0 for slot, _, _, _ in g.slots) or len(D.corners(bytes(r.gfx[g.ib.data:g.ib.data + g.ib.count * g.ib.stride]))) < 2:
                    continue
                _, old, area = next(parts, (0, None, 0))
                if not old or d.shader_names[s] != L.BUILDING_SHADER:
                    continue
                key = max(old, key=old.get)
                colour, h = MATCH['colours'].get(key[0]), r.sp(shaders + 8 * s)
                dif = ZDR.u64(r.sys, DW.texture_records(r, h)[D.DIFFUSE] + 8)
                if colour is None or dif not in MEAN or old[key] < CLEAR * sum(old.values()):
                    continue
                w = want[r.sp(h + 8) + L.CONST_AT]
                w[0] += linear(colour) * area
                w[1] += area
                w[2] = dif
    out, m2 = {}, 0
    for at, (total, area, dif) in want.items():
        switch, *now = struct.unpack_from('<4f', r.sys, at + 39 * 4)
        new = better(total / area, MEAN[dif], now) if area and not switch else None
        if new:
            out[16 + at + 40 * 4] = (now, new)
            m2 += area
    return f, out, m2


def put(path, places):
    with open(path, 'r+b') as h:
        for at, v in places:
            h.seek(at)
            h.write(struct.pack('<3f', *v))


def main(folder, matches, mats, vise, undo, do=''):
    old = json.load(open(undo)) if os.path.exists(undo) else {}
    if do == 'undo':
        for f, places in old.items():
            put(f'{folder}/{f}', places)
        os.remove(undo)
        return print(len(old), 'files put back')
    names = sorted(f for f in pickle.load(open(matches, 'rb'))['files'] if os.path.exists(f'{folder}/{f}'))
    with ProcessPoolExecutor(6, initializer=start, initargs=(folder, matches, mats, vise)) as ex:
        found = [x for x in ex.map(one, names, chunksize=12) if x[1]]
    print(len(names), 'files,', len(found), do or 'would change', '-', sum(len(x[1]) for x in found), 'tints,', round(sum(x[2] for x in found)), 'm2')
    if do:
        for f, places, _ in found:
            have = {at for at, _ in old.get(f, [])}
            old.setdefault(f, []).extend([at, v[0]] for at, v in places.items() if at not in have)
        save(undo, old)                 # before the first file changes
        for f, places, _ in found:
            put(f'{folder}/{f}', [(at, v[1]) for at, v in places.items()])


if __name__ == '__main__':
    main(*sys.argv[1:])

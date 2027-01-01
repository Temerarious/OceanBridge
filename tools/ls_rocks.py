"""Gives the cliffs and the loose stone of the finished map the game's own rock, in the colour that each had.

The first conversion kept the old map's rock pictures, one stretched over seven metres and more. The rocks of the new game show one
picture on about four metres, with relief and grain of their own. The picture is therefore repeated twice as often: twice exactly,
so that it still runs on from one piece to the next.

usage: ls_rocks.py <folder of pieces> <matches.pkl> <rocks.json> <VISE scripts> <keep the old files in> [write] [again=<folder of kept files with all triangles>] [only names that start with this, ...]
With `again` it corrects parts that already have rock: those whose rock is no longer in the list, and earth that got loose stone.
rocks.json: {"cliff": [...], "scree": [...], "soil": [...]}, each {"dif", "spec", "bump", "detail": [name, number], "mean": [r, g, b]}"""
import collections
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
from ls_wall_kinds import BUMP, DIFFUSE, GRAIN, SHADER, SHINE, linear, pieces  # noqa: E402

STAYS = re.compile(r'grass|veg|mntridge001a|gav_rock0[234]|coastalrock|uwrock|breaker006|bridge|metal|road|track|wall|brick|roof|tile|floor|_a$')   # green, or no rock
SOIL = re.compile(r'mntridge|mntearthrock|soil(?!scree)|mudbank|erodedbank')                    # earth, with a stone here and there
SCREE = re.compile(r'breaker|scree|shalerock|rubblerock|redearthstones|earthstone')
ROCK = re.compile(r'rock|cliff|erod|strata')
CLEAR = .6
RELIEF, GRAINS = 1.0, (.65, .85, 10.0, 10.0)
SOIL_RELIEF, SOIL_GRAINS = .6, (.6, .9, 20.0, 20.0)          # as the other ground of the map has them
#                # how deep; grain: strength in shine and relief, times per picture


def rock_kind(name):
    """'cliff', 'scree', 'soil' or None for the name of an old picture"""
    if STAYS.search(name):
        return None
    return 'soil' if SOIL.search(name) else 'scree' if SCREE.search(name) else 'cliff' if ROCK.search(name) else None


def twice(uv, tris):
    """coordinates that repeat the picture twice as often, every connected piece moved by whole pictures into the format's range; None if one does not fit"""
    of = pieces(tris, len(uv))
    t = uv * 2.0
    lo, hi = np.full(t.shape, np.inf), np.full(t.shape, -np.inf)
    np.minimum.at(lo, of, t)
    np.maximum.at(hi, of, t)
    t -= np.rint((lo[of] + hi[of]) / 2)
    return t if np.abs(t[np.unique(tris)]).max() <= 4 else None


def pick(name, kind, want, rocks):
    """the rock for this old picture: one that is light enough (a tint only darkens), always the same for the same name"""
    these = rocks[kind]
    light = [m for m in these if (linear(m['mean']) >= .9 * np.asarray(want)).all()] or [max(these, key=lambda m: sum(m['mean']))]
    return light[sum(name.encode()) % len(light)]


def tint(want, mean):
    """what turns a picture with this mean colour into the wanted one; it cannot make it lighter, but keeps the hue"""
    t = np.asarray(want) / np.maximum(linear(mean), .003)
    return np.clip(t / max(t.max(), 1.0), .02, 1.0).tolist()


LIGHT, AMONG = np.array([.21, .72, .07]), .30


def lifted(want):
    """a rock's old colour, lighter: the ground around it has the brightness of the new map, and among it dark old rock looks like black patches"""
    want = np.asarray(want, float)
    return want * max(1.0, (AMONG / max(want @ LIGHT, 1e-4)) ** .5)


def wrong(kind, now, rocks):
    """does a part of this kind that shows the picture `now` need another one?"""
    return now not in [m['dif'][0] for m in rocks[kind]]


def start(vise, folder, matches, rocks, keep, write, again=None):
    global DW, ZDR, D, FOLDER, MATCH, ROCKS, KEEP, WRITE, AGAIN
    AGAIN = again
    import ls_drawn as D
    import ls_rage9 as L
    DW, ZDR = L.tools(vise)
    FOLDER, KEEP, WRITE = folder, keep, write
    MATCH, ROCKS = pickle.load(open(matches, 'rb')), json.load(open(rocks))


def one(f):
    done = collections.Counter()
    if all(place is None for place, _ in MATCH['files'][f]):       # a file that the map does not use
        return f, done
    raw = open(f'{FOLDER}/{f}', 'rb').read()
    r = ZDR.Resource(raw[16:], struct.unpack_from('<I', raw, 8)[0] & 0x7FFFFFF0)
    gfx = bytearray(r.gfx)
    whole = r.gfx
    if AGAIN and os.path.exists(f'{AGAIN}/{f}'):                   # the parts are counted by their triangles, some are taken out since
        b = open(f'{AGAIN}/{f}', 'rb').read()
        whole = ZDR.Resource(b[16:], struct.unpack_from('<I', b, 8)[0] & 0x7FFFFFF0).gfx
        assert len(whole) == len(r.gfx), f
    ptr = [r.sp(r.sp(0x30) + 8 * i) for i in range(struct.unpack_from('<H', r.sys, 0x38)[0])] if f.endswith('.zdd') else [0]
    assert len(ptr) == len(MATCH['files'][f]), f
    for p, (place, parts) in zip(ptr, MATCH['files'][f]):
        parts, d = iter(parts), ZDR.Drawable(r, p)
        shaders, changed = r.sp(d.group + 16), {}
        for m in next((x for x in d.lods if x), []):
            for g, s in zip(m.geometries, m.shaders):
                t = D.corners(bytes(whole[g.ib.data:g.ib.data + g.ib.count * g.ib.stride]))
                if len(t) < 2 or all(slot != 0 for slot, _, _, _ in g.slots):
                    continue
                picture, old, area = next(parts)
                if place is None or not old or picture >> 52 != 0xFFF:
                    continue
                key, name = max(old, key=old.get)
                kind, colour = rock_kind(name), MATCH['colours'].get(key)
                h = r.sp(shaders + 8 * s)
                if kind is None or colour is None or old[key, name] < CLEAR * sum(old.values()) or d.shader_names[s] != SHADER or r.sys[h + 0x39]:
                    continue
                slot = next((x for x in g.slots if x[0] == 28), None)
                if not slot or slot[3] != 38 or slot[2] != 4 or changed.get(s, name) != name:
                    done['left alone'] += 1
                    continue
                rec = DW.texture_records(r, h)
                now = ZDR.u64(r.sys, rec[DIFFUSE] + 8)
                if AGAIN:
                    if s in changed or now >> 52 == 0xFFF or not wrong(kind, now, ROCKS):
                        continue
                elif s not in changed:
                    assert ZDR.u64(r.sys, rec[DIFFUSE] + 8) == picture, f'{f}: the matches are older than the file'
                n = D._vertices(g)
                here = g.vb.data + slot[1]
                uv = None if AGAIN else twice(np.frombuffer(r.gfx, '<i2', 2 * n, here).reshape(-1, 2) / 32767 * 4, t)
                if uv is not None:
                    gfx[here:here + 4 * n] = np.clip(np.rint(uv / 4 * 32767), -32767, 32767).astype('<i2').tobytes()
                changed[s] = name
                want = lifted(linear(colour))
                new = pick(name, kind, want, ROCKS)
                for k, w in ((DIFFUSE, 'dif'), (SHINE, 'spec'), (BUMP, 'bump'), (GRAIN, 'detail')):
                    struct.pack_into('<Q', r.sys, rec[k] + 8, new[w][0])
                    struct.pack_into('<I', r.sys, rec[k] - 8, new[w][1])
                at = r.sp(h + 8) + 8
                q = list(struct.unpack_from('<60f', r.sys, at))
                q[3], q[44:48] = (SOIL_RELIEF, SOIL_GRAINS) if kind == 'soil' else (RELIEF, GRAINS)
                q[39], q[40:43] = 1.0, tint(want, new['mean'])      # 39: without it the tint does not show
                struct.pack_into('<60f', r.sys, at, *q)
                done[kind] += 1
                done['m2'] += area
                done['not repeated more often'] += uv is None
    if done['m2'] and WRITE:
        os.makedirs(KEEP, exist_ok=True)
        if not os.path.exists(f'{KEEP}/{f}'):
            shutil.copy2(f'{FOLDER}/{f}', f'{KEEP}/{f}')
        with open(f'{FOLDER}/{f}.tmp', 'wb') as o:
            o.write(raw[:16] + bytes(r.sys) + bytes(gfx))
        os.replace(f'{FOLDER}/{f}.tmp', f'{FOLDER}/{f}')
    return f, done


def main(folder, matches, rocks, vise, keep, *more):
    again = next((m[6:] for m in more if m.startswith('again=')), None)
    only = tuple(m for m in more if m != 'write' and not m.startswith('again='))
    names = sorted(f for f in pickle.load(open(matches, 'rb'))['files'] if not only or f.startswith(only))
    total, files = collections.Counter(), 0
    with ProcessPoolExecutor(6, initializer=start, initargs=(vise, folder, matches, rocks, keep, 'write' in more, again)) as ex:
        for _, got in ex.map(one, names, chunksize=8):
            total.update(got)
            files += got['m2'] > 0
    print(len(names), 'files looked at,', files, 'changed' if 'write' in more else 'would change (nothing written)', {k: round(v) for k, v in total.items()})


if __name__ == '__main__':
    main(*sys.argv[1:])

"""Grass that is nearly black: the layer that lay under fur grass, which is not drawn here. It gets the light picture
of the same grass, toned down to an even green.

usage: ls_under_grass.py <mods/stream/addon> <VISE scripts> <table of own pictures: name -> [number, short number]> <keep the old files in> [write]"""
import collections
import json
import os
import shutil
import struct
import sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
TINT = 40                                                      # where the colour stands among a shader's numbers
# dark picture: (light one, its mean colour, the colour it should come out with)
SWAP = {'im_grass13bdeep': ('ag_green_meadow_diff', (146, 153, 116), (92, 98, 66)),
        'im_grass10deepb': ('im_grass10deepb_fur_hf', (139, 163, 123), (72, 94, 52)),
        'im_grass13bdeep_greener': ('ag_green_meadow_diff', (146, 153, 116), (78, 104, 52)),
        'tf_rsn_darkscrub1': ('ag_green_meadow_diff', (146, 153, 116), (80, 88, 56))}


def linear(c):
    c = c / 255
    return c / 12.92 if c <= .04045 else ((c + .055) / 1.055) ** 2.4


def tint(has, wants):
    return [linear(w) / linear(h) for h, w in zip(has, wants)]


def start(vise, pictures, stream, keep, write):
    global DW, ZDR, L, TO, STREAM, KEEP, WRITE
    import ls_rage9 as L
    DW, ZDR = L.tools(vise)
    own = json.load(open(pictures))
    TO = {own[a][0]: (*own[b], tint(has, wants)) for a, (b, has, wants) in SWAP.items()}
    STREAM, KEEP, WRITE = stream, keep, write


def one(name):
    import ls_drawn as D
    path = f'{STREAM}/{name}'
    raw = open(path, 'rb').read()
    if not any(struct.pack('<Q', k) in raw for k in TO):
        return 0
    r = ZDR.Resource(raw[16:], struct.unpack_from('<I', raw, 8)[0] & 0x7FFFFFF0)
    at = [r.sp(r.sp(0x30) + 8 * i) for i in range(struct.unpack_from('<H', r.sys, 0x38)[0])] if name.endswith('.zdd') else [0]
    done = 0
    for p in at:
        d = ZDR.Drawable(r, p)
        shaders = r.sp(d.group + 16)
        for s, kind in enumerate(d.shader_names):
            h = r.sp(shaders + 8 * s)
            rec = DW.texture_records(r, h).get(D.DIFFUSE)
            new = TO.get(ZDR.u64(r.sys, rec + 8)) if rec is not None and kind == L.BUILDING_SHADER else None
            if new is None:
                continue
            struct.pack_into('<Q', r.sys, rec + 8, new[0])
            struct.pack_into('<I', r.sys, rec - 8, new[1])
            struct.pack_into('<3f', r.sys, r.sp(h + 8) + L.CONST_AT + 4 * TINT, *new[2])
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
    return done


def main(stream, vise, pictures, keep, write=''):
    names = [f'{d}/{f}' for d in ('lscity', 'lsrest') for f in sorted(os.listdir(f'{stream}/{d}')) if f.endswith(('.zdr', '.zdd'))]
    with ProcessPoolExecutor(6, initializer=start, initargs=(vise, pictures, stream, keep, write == 'write')) as ex:
        got = list(ex.map(one, names, chunksize=16))
    print('files', sum(n > 0 for n in got), 'parts', sum(got), 'written' if write == 'write' else 'nothing written')


if __name__ == '__main__':
    main(*sys.argv[1:])

"""Reads finished models back: the triangles that the game draws, with the shader and picture of each."""
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
DIFFUSE = 0xC8E8C282


def positions(gfx, at, count, offset):
    """packed corners of a vertex buffer: two axes with 24 bits, one with 16; a word in its head tells which"""
    v = np.frombuffer(gfx, '<u8', count, at + offset)
    lo, scale = np.frombuffer(gfx, '<f4', 3, at + 96), np.frombuffer(gfx, '<f4', 3, at + 112)
    eight, sixteen = np.uint64(0xFF), np.uint64(0xFFFF)
    a = (v >> np.uint64(8)) & np.uint64(0xFFFFFF)
    b = (v & eight) | ((v >> np.uint64(32)) & sixteen) << np.uint64(8)
    c = v >> np.uint64(48)
    p = np.stack([a * scale[0] + lo[0], b * scale[1] + lo[1], c * scale[2] + lo[2]], -1)
    short = struct.unpack_from('<I', gfx, at + 108)[0]          # the axis with 16 bits
    if short not in (0, 2):
        raise ValueError(f'unknown order of axes: {short}')
    return p if short == 2 else p[:, ::-1]


def corners(ib):
    """clustered index buffer -> n x 3 vertex numbers"""
    flags, tris, refs = struct.unpack_from('<3I', ib, 0)
    n = flags & (0xFFFF if flags & 0x40000000 else 0x7FFFFFFF)
    head = np.frombuffer(ib, '<u4', 4 * n, 12).reshape(n, 4)
    counts, starts = head[:, 0], head[:, 1]
    at = 12 + 16 * n
    word = np.frombuffer(ib, '<u4', tris, at)
    ref = np.frombuffer(ib, '<u2', refs, at + 4 * tris)
    of = np.repeat(np.arange(n), (counts >> 7 & 0x7F) + 1)[:tris]
    base = (starts & 0xFFFF)[of].astype(np.int64)
    local = np.stack([word & 0x7F, word >> 7 & 0x7F, word >> 14 & 0x7F], 1)
    return ref[base[:, None] + local].astype(np.int64)


def models(path, DW, ZDR):
    """{file name, or the name's joaat number in a .zdd: [(triangles n x 3 x 3 round the model's middle, shader, picture, opaque)]}"""
    raw = open(path, 'rb').read()
    size = struct.unpack_from('<I', raw, 8)[0] & 0x7FFFFFF0
    r = ZDR.Resource(raw[16:], size)
    if path.lower().endswith('.zdd'):
        a = r.sp(0x30)
        n = struct.unpack_from('<H', r.sys, 0x38)[0]
        at, h = [r.sp(a + 8 * i) for i in range(n)], r.sp(0x20)
        keys = [ZDR.u32(r.sys, h + 4 * i) for i in range(n)]
    else:
        at, keys = [0], [os.path.basename(path)[:-4]]
    out = {}
    for key, p in zip(keys, at):
        d = ZDR.Drawable(r, p)
        shaders = r.sp(d.group + 16)
        got = []
        for m in next((l for l in d.lods if l), []):
            for g, s in zip(m.geometries, m.shaders):
                t = corners(bytes(r.gfx[g.ib.data:g.ib.data + g.ib.count * g.ib.stride]))
                if len(t) < 2:
                    continue
                place = next((o for slot, o, _, _ in g.slots if slot == 0), None)
                if place is None:
                    continue
                v = positions(r.gfx, g.vb.data, _vertices(g), place)
                here = r.sp(shaders + 8 * s)
                rec = DW.texture_records(r, here)
                pic = ZDR.u64(r.sys, rec[DIFFUSE] + 8) if rec.get(DIFFUSE) is not None else 0
                got.append((v[t], d.shader_names[s], pic, r.sys[here + 0x39] == 0))
        out[key] = got
    return out


def _vertices(g):
    """how many corners the buffer holds, from where its next part starts"""
    first = next(o for s, o, _, _ in g.slots if s == 0)
    later = [o for _, o, _, _ in g.slots if o > first]
    return (min(later) - first) // 8 if later else g.vertices

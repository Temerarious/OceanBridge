"""Gives walls their own picture back.

upgrade_leonida_materials.py once put rougher pictures in place of the plain wall pictures all over the map. Several of those are sheets
made for one certain building (vents, stairs, a control panel, a tread plate), and none has the size of the one it replaced.
Each part gets the plain picture again, with the relief and the fine grain that belong to it.

usage: ls_plain_walls.py <mods/stream/addon> <VISE scripts> <keep the old files in> [write] [only names that start with this, ...]"""
import collections
import os
import shutil
import struct
import sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
SHADER = 0xBCF03FC1
DIFFUSE, SHINE, BUMP, GRAIN = 0xC8E8C282, 0xC6F46E79, 0x1E77BF4C, 0x739E3D0D
MATT, FINE = (0x0484AE37E87F206E, 4276157906), (0x59932052CC65CBEE, 2989521796)
# wrong picture -> what the part had before: picture, shine, relief, grain
WALLS = {
    0xA13FA6986239067D: ((0x155D9C78CB73E602, 3919882218), MATT, (0xE4CBDABC7F1E9A83, 2302814762), (0xEEB3A4A2151258B0, 1744019470)),
    0xDBC87813BF2985D3: ((0xB0D9714424C8FD13, 1694130220), MATT, (0x984614F3CA6C6FD5, 1188501575), FINE),
    0x331C52682DA10FFB: ((0x528F1605DE6FE39D, 2700360493), MATT, (0x073780EB65F15F37, 2421070583), FINE),
    0x41B5ED3A263CDC70: ((0xDC37758BBA21F2E0, 1245415984), MATT, (0x1D30C57E9565758A, 2400978628), (0x6E4F2F59813787A1, 153680300)),
    0x2A8B073D1194C2C2: ((0x82F20B80697F7332, 3847070151), MATT, (0x8772374B5E99B71A, 1699243230), FINE),
    0x016760F1A1827B8D: ((0x84CAE30719DEE5E6, 263759364), (0xFE4D76B53D03413E, 1634928059), (0xE8A405A4C1819C06, 4283383845), (0x7E9EE5C713EA1D71, 3160521623)),
}
# These two are also used as they are meant to be, on rebuilt fronts: only parts with the numbers that the old tool wrote are changed.
SHARED = {0x331C52682DA10FFB, 0x41B5ED3A263CDC70}
RELIEF, GRAIN_ON, GRAIN_TIMES = 3, 45, (46, 47)               # places among a shader's numbers
WOOD = 0x016760F1A1827B8D
WOOD_TINT = .72                                               # the old tool darkened wood by this much


def by_old_tool(numbers):
    """do the numbers of a part show that the old tool was here? (it raised relief to 1.3 or more, and grain to .7 and .9)"""
    return numbers[RELIEF] >= 1.295 and numbers[44] >= .695 and numbers[GRAIN_ON] >= .895


def repaired(picture, numbers):
    """the shader numbers a part gets with its own picture back, or None: this part stays as it is"""
    if picture not in WALLS or picture in SHARED and not by_old_tool(numbers):
        return None
    out = list(numbers)
    wood = picture == WOOD
    if wood and by_old_tool(numbers):
        out[40:43] = [min(1., v / WOOD_TINT) for v in out[40:43]]
    out[RELIEF] = .2 if wood else 1.
    out[44], out[GRAIN_ON] = 0., .5
    for i in GRAIN_TIMES:
        out[i] = 7. if wood else 24.
    return out


def start(vise, stream, keep, write):
    global DW, ZDR, STREAM, KEEP, WRITE
    import ls_rage9 as L
    DW, ZDR = L.tools(vise)
    STREAM, KEEP, WRITE = stream, keep, write


def one(name):
    path = f'{STREAM}/{name}'
    raw = open(path, 'rb').read()
    if not any(struct.pack('<Q', k) in raw for k in WALLS):
        return {}
    r = ZDR.Resource(raw[16:], struct.unpack_from('<I', raw, 8)[0] & 0x7FFFFFF0)
    at = [r.sp(r.sp(0x30) + 8 * i) for i in range(struct.unpack_from('<H', r.sys, 0x38)[0])] if name.endswith('.zdd') else [0]
    done, seen = collections.Counter(), set()
    for p in at:
        d = ZDR.Drawable(r, p)
        shaders = r.sp(d.group + 16)
        for i, kind in enumerate(d.shader_names):
            h = r.sp(shaders + 8 * i)
            if kind != SHADER or h in seen or r.sys[h + 0x39]:
                continue
            seen.add(h)
            rec = DW.texture_records(r, h)
            if any(rec.get(k) is None for k in (DIFFUSE, SHINE, BUMP, GRAIN)):
                continue
            picture, place = ZDR.u64(r.sys, rec[DIFFUSE] + 8), r.sp(h + 8) + 8
            numbers = repaired(picture, struct.unpack_from('<60f', r.sys, place))
            if numbers is None:
                continue
            for k, (own, short) in zip((DIFFUSE, SHINE, BUMP, GRAIN), WALLS[picture]):
                struct.pack_into('<Q', r.sys, rec[k] + 8, own)
                struct.pack_into('<I', r.sys, rec[k] - 8, short)
            struct.pack_into('<60f', r.sys, place, *numbers)
            done['%016x' % picture] += 1
    if done and WRITE:
        kept = f'{KEEP}/{name}'
        os.makedirs(os.path.dirname(kept), exist_ok=True)
        if not os.path.exists(kept):
            shutil.copy2(path, kept)
        with open(path + '.tmp', 'wb') as f:
            f.write(raw[:16] + bytes(r.sys) + bytes(r.gfx))
        assert os.path.getsize(path + '.tmp') == len(raw)
        os.replace(path + '.tmp', path)
    return dict(done)


def main(stream, vise, keep, *more):
    write = 'write' in more
    only = tuple(m for m in more if m != 'write')
    names = [f'{d}/{f}' for d in sorted(os.listdir(stream)) if d.startswith(('lsc', 'lsr', 'lsb', 'cayo'))
             for f in sorted(os.listdir(f'{stream}/{d}')) if f.endswith(('.zdr', '.zdd')) and (not only or f.startswith(only))]
    total, files = collections.Counter(), 0
    with ProcessPoolExecutor(8, initializer=start, initargs=(vise, stream, keep, write)) as ex:
        for got in ex.map(one, names, chunksize=16):
            total.update(got)
            files += bool(got)
    print(len(names), 'files looked at,', sum(total.values()), 'parts in', files, 'files', 'changed' if write else '(nothing written)', dict(total))


if __name__ == '__main__':
    main(*sys.argv[1:])

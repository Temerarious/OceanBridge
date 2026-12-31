"""Gives the pieces of old ground that stay on the map the relief and shine of their soil, the same as the land beside them.

The conversion put the relief of asphalt on every one of them, sand and grass too: they looked like cobbles.
Run it after ls_one_ground.py, which starts again from the files it has kept.

usage: ls_soil_relief.py <folder of pieces> <VISE scripts> <keep the old files in> [write]"""
import os
import shutil
import struct
import sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ls_wall_kinds import BUMP, DIFFUSE, SHADER, SHINE  # noqa: E402

ASPHALT = 0x0DAC279EBDCC8F60
MATT = 0xD68238F72B4F4AEF, 3473744149                            # for soils whose own shine picture has other data in its red part
SOILS = {                                                        # picture: (relief, shine), as the land's own tiles have them
    0x2677B523704E9EFA: ((0x0A5F23FF9E3D67E9, 2552040363), MATT),                              # dry grass
    0x5F4F90797712B5D3: ((0x8789371C91F6BDE8, 407875806), (0x3E0C09BC3C53E997, 1711558042)),   # green grass
    0x4DBD264EF25F1F6B: ((0x984614F3CA6C6FD5, 1188501575), (0x4D8BD2525854BF93, 1955968740)),  # dirt; its relief is even
    0x1DE9B2B6FDED084B: ((0x859FD77D81EC1D56, 877717279), MATT),                               # sand
}


def soil(picture, relief):
    """(relief, shine) for a part with this picture and relief; None if it is no soil or has a relief of its own"""
    return SOILS.get(picture) if relief == ASPHALT else None


def start(vise, folder, keep, write):
    global DW, ZDR, FOLDER, KEEP, WRITE
    import ls_rage9 as L
    DW, ZDR = L.tools(vise)
    FOLDER, KEEP, WRITE = folder, keep, write


def one(f):
    raw = open(f'{FOLDER}/{f}', 'rb').read()
    if struct.pack('<Q', ASPHALT) not in raw:
        return 0
    r, n = ZDR.Resource(raw[16:], struct.unpack_from('<I', raw, 8)[0] & 0x7FFFFFF0), 0
    for p in ([r.sp(r.sp(0x30) + 8 * i) for i in range(struct.unpack_from('<H', r.sys, 0x38)[0])] if f.endswith('.zdd') else [0]):
        d = ZDR.Drawable(r, p)
        shaders = r.sp(d.group + 16)
        for s, name in enumerate(d.shader_names):
            if name != SHADER:
                continue
            rec = DW.texture_records(r, r.sp(shaders + 8 * s))
            if any(rec.get(k) is None for k in (DIFFUSE, BUMP, SHINE)):
                continue
            new = soil(ZDR.u64(r.sys, rec[DIFFUSE] + 8), ZDR.u64(r.sys, rec[BUMP] + 8))
            if new:
                for k, (key, number) in zip((BUMP, SHINE), new):
                    struct.pack_into('<Q', r.sys, rec[k] + 8, key)
                    struct.pack_into('<I', r.sys, rec[k] - 8, number)
                n += 1
    if n and WRITE:
        os.makedirs(KEEP, exist_ok=True)
        if not os.path.exists(f'{KEEP}/{f}'):
            shutil.copy2(f'{FOLDER}/{f}', f'{KEEP}/{f}')
        with open(f'{FOLDER}/{f}.tmp', 'wb') as o:
            o.write(raw[:16] + bytes(r.sys) + bytes(r.gfx))
        assert os.path.getsize(f'{FOLDER}/{f}.tmp') == len(raw), f
        os.replace(f'{FOLDER}/{f}.tmp', f'{FOLDER}/{f}')
    return n


def main(folder, vise, keep, *more):
    names = sorted(f for f in os.listdir(folder) if f.endswith(('.zdr', '.zdd')))
    with ProcessPoolExecutor(5, initializer=start, initargs=(vise, folder, keep, 'write' in more)) as ex:
        got = list(ex.map(one, names, chunksize=16))
    print(len(names), 'files,', sum(g > 0 for g in got), 'changed,' if 'write' in more else 'would change (nothing written),', sum(got), 'parts')


if __name__ == '__main__':
    main(*sys.argv[1:])

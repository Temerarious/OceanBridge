"""Takes relief off surfaces that it does not belong to.

ls_upgrade_bumps.py once laid the relief of a few native materials over other pictures, at twice the strength the game uses or more.
A native picture gets the relief made for it again. A picture of the map's own has none made for it: it keeps the one it has at the usual
strength, and asphalt gets the low strength and fine grain that the native asphalt has.
Pictures, shine and colours stay as they are.

usage: ls_true_relief.py <folder of pieces> <leonida materials.json> <VISE scripts> <keep the old files in> [write]"""
import collections
import json
import os
import shutil
import struct
import sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
SHADER = 0xBCF03FC1
DIFFUSE, BUMP, GRAIN = 0xC8E8C282, 0x1E77BF4C, 0x739E3D0D
TAR, ASPHALT = 0x4A18EB507CAEF2C4, 28
RELIEF, USUAL = 3, .6


def wanted(picture, bump, strength, by, mats):
    """(relief picture, strength, grain picture, four grain numbers) for a part, or None: it is right; None inside: leave that as it is"""
    i = by.get(picture)
    if i is not None:
        m = mats[i]
        if bump == m['bump'][0]:
            return None
        q = struct.unpack('<60f', bytes.fromhex(m['consts']))
        return m['bump'], q[RELIEF], m['detail'], q[44:48]
    if bump == TAR:
        m = mats[ASPHALT]
        q = struct.unpack('<60f', bytes.fromhex(m['consts']))
        return m['bump'], min(q[RELIEF], USUAL), m['detail'], q[44:48]
    return (None, USUAL, None, None) if strength > 1.0 else None


def start(vise, folder, mats, keep, write):
    global DW, ZDR, FOLDER, MATS, BY, KEEP, WRITE
    import ls_rage9 as L
    DW, ZDR = L.tools(vise)
    FOLDER, KEEP, WRITE, MATS = folder, keep, write, json.load(open(mats))
    BY = {m['dif'][0]: i for i, m in enumerate(MATS)}


def one(f):
    raw = open(f'{FOLDER}/{f}', 'rb').read()
    r = ZDR.Resource(raw[16:], struct.unpack_from('<I', raw, 8)[0] & 0x7FFFFFF0)
    done, seen = collections.Counter(), set()
    for p in [r.sp(r.sp(0x30) + 8 * i) for i in range(struct.unpack_from('<H', r.sys, 0x38)[0])] if f.endswith('.zdd') else [0]:
        d = ZDR.Drawable(r, p)
        shaders = r.sp(d.group + 16)
        used = {s for l in d.lods if l for m in l for s in m.shaders}
        for i, kind in enumerate(d.shader_names):
            h = r.sp(shaders + 8 * i)
            if kind != SHADER or i not in used or h in seen:
                continue
            seen.add(h)
            rec = DW.texture_records(r, h)
            if any(rec.get(k) is None for k in (DIFFUSE, BUMP, GRAIN)):
                continue
            picture, bump, at = ZDR.u64(r.sys, rec[DIFFUSE] + 8), ZDR.u64(r.sys, rec[BUMP] + 8), r.sp(h + 8) + 8
            got = wanted(picture, bump, struct.unpack_from('<f', r.sys, at + 4 * RELIEF)[0], BY, MATS)
            if not got:
                continue
            for k, new in ((BUMP, got[0]), (GRAIN, got[2])):
                if new:
                    struct.pack_into('<Q', r.sys, rec[k] + 8, new[0])
                    struct.pack_into('<I', r.sys, rec[k] - 8, new[1])
            struct.pack_into('<f', r.sys, at + 4 * RELIEF, got[1])
            if got[3]:
                struct.pack_into('<4f', r.sys, at + 4 * 44, *got[3])
            done['native' if picture in BY else 'asphalt' if bump == TAR else 'strength'] += 1
    if done and WRITE:
        os.makedirs(KEEP, exist_ok=True)
        if not os.path.exists(f'{KEEP}/{f}'):
            shutil.copy2(f'{FOLDER}/{f}', f'{KEEP}/{f}')
        with open(f'{FOLDER}/{f}.tmp', 'wb') as o:
            o.write(raw[:16] + bytes(r.sys) + bytes(r.gfx))
        assert os.path.getsize(f'{FOLDER}/{f}.tmp') == len(raw)
        os.replace(f'{FOLDER}/{f}.tmp', f'{FOLDER}/{f}')
    return dict(done), len(raw) if done else 0


def main(folder, mats, vise, keep, *more):
    names, total, files, size = sorted(f for f in os.listdir(folder) if f.endswith(('.zdr', '.zdd'))), collections.Counter(), 0, 0
    with ProcessPoolExecutor(5, initializer=start, initargs=(vise, folder, mats, keep, 'write' in more)) as ex:
        for got, n in ex.map(one, names, chunksize=8):
            total.update(got)
            files, size = files + bool(got), size + n
    print(os.path.basename(folder), len(names), 'files looked at,', dict(total), 'parts in', files, f'files ({size / 1e6:.0f} MB)', 'changed' if 'write' in more else '(nothing written)')


if __name__ == '__main__':
    main(*sys.argv[1:])

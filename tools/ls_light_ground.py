"""Brings the near blended ground close to the brightness of the far ground. The near ground carries the old map's light and dark in its points, which
made it half as bright as its pictures; the far ground has no such colours, so a hill changed its brightness where the near pieces end.

usage: ls_light_ground.py <vise scripts> <folder for the old files> [write | undo] <folder of finished ground> [<folder> ...]
Only the points' colours change, in place, by the same rule as `lighter` in ls_soft_ground.py. write: every file is copied first.
Ground that is light already is refused, so it cannot be done twice. Pieces made by ls_soft_ground.py from now on are light from the start."""
import concurrent.futures
import glob
import os
import shutil
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ls_ground_paint import FAMILY
from ls_soft_ground import LIGHT, lighter

COLOUR = 24                             # the part of a point that holds its colour
DARKEST = .3 ** LIGHT * 255 - 2         # darker than this is no point of lightened ground


def places(raw, library, ZDR):
    """(start in the file, points) of the colours of each piece of blended ground"""
    from ls_drawn import _vertices
    size = struct.unpack_from('<I', raw, 8)[0] & 0x7FFFFFF0
    r = ZDR.Resource(raw[16:], size)
    a = r.sp(0x30) if library else None
    out = {}
    for p in [r.sp(a + 8 * i) for i in range(struct.unpack_from('<H', r.sys, 0x38)[0])] if library else [0]:
        d = ZDR.Drawable(r, p)
        shaders = r.sp(d.group + 16)
        for lod in d.lods:
            for m in lod or []:
                for g, s in zip(m.geometries, m.shaders):
                    if ZDR.u32(r.sys, r.sp(shaders + 8 * s)) != FAMILY:
                        continue
                    o = next(o for slot, o, _, _ in g.slots if slot == COLOUR)
                    out[16 + size + g.vb.data + o] = _vertices(g)
    return sorted(out.items())


def lifted(raw, at):
    """the file with lighter colours, and its darkest one before; the fourth byte of a colour stays"""
    new, least = np.frombuffer(raw, np.uint8).copy(), 255
    for o, n in at:
        c = new[o:o + 4 * n].reshape(-1, 4)
        if len(c) != n or (c[:, 3] != 255).any():
            raise ValueError('no colours where they should stand')
        least = min(least, int(c[:, :3].min()))
        c[:, :3] = np.rint(lighter(c[:, :3] / 255) * 255)
    return new.tobytes(), least


def one(job):
    f, vise, do, old = job
    from ls_rage9 import tools
    ZDR = tools(vise)[1]
    raw = open(f, 'rb').read()
    new, least = lifted(raw, places(raw, f.endswith('.zdd'), ZDR))
    if do:
        if not os.path.exists(old):
            os.makedirs(os.path.dirname(old), exist_ok=True)
            shutil.copy2(f, old + '.tmp')
            os.replace(old + '.tmp', old)
        with open(f + '.tmp', 'wb') as h:
            h.write(new)
        os.replace(f + '.tmp', f)
    return least


def main(vise, keep, *rest):
    do = rest[0] if rest and rest[0] in ('write', 'undo') else ''
    folders = rest[1:] if do else rest
    files = {f: f'{keep}/{i}-{os.path.basename(d)}/{os.path.basename(f)}' for i, d in enumerate(folders) for f in sorted(glob.glob(d + '/*.zd[rd]'))}
    if do == 'undo':
        missing = [f for f, old in files.items() if not os.path.exists(old)]
        if missing:
            sys.exit(f'{len(missing)} files have no old copy: nothing put back')
        for f, old in files.items():
            shutil.copy2(old, f)
        return print(len(files), 'files put back')
    with concurrent.futures.ProcessPoolExecutor(4) as pool:
        least = list(pool.map(one, [(f, vise, '', old) for f, old in files.items()], chunksize=32))
        if not least or min(least) >= DARKEST:
            sys.exit('this ground is light already: nothing changed')
        if do:
            list(pool.map(one, [(f, vise, do, old) for f, old in files.items()], chunksize=32))
    print(len(files), 'files', do or 'would change', '; darkest colour before', min(least))


if __name__ == '__main__':
    main(*sys.argv[1:])

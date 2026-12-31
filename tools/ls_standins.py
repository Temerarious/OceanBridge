"""Takes the old map's rough far-away hills out of the finished pieces and gives the real land its height back there.

The old map drew some hills from afar as one rough model. The first conversion took them for real ground: it kept them, and pushed the
detailed land down until it lay below them. They are known by the picture that they had, and lie at the height of the original ground.

usage: ls_standins.py <folder of pieces> <matches.pkl> <VISE scripts> <original ground .npz> <land .npz> <floor .npy of ls_clear_ground.py>
                      <out .npz> <keep the old files in> [write]"""
import os
import pickle
import re
import shutil
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ls_clear_ground import lower, points, reach  # noqa: E402

FAR = re.compile(r'^[a-z]+\d+_\d+_slod\d$')                   # a district's far picture, "ab3_06_slod4"
NEAR_TRUE = 1.5                                               # metres: such a hill follows the original ground this closely


def raised(land, true, on, floor):
    """the land with its true height wherever `on`, and still under every road (`floor`: heights of roads, inf where there is none)"""
    z = np.where(on, true, land)
    under = lower(z, floor)
    touched = reach(on, 3, np.maximum)
    return np.where(touched, np.maximum(np.minimum(under, z), np.minimum(land, z)), land).astype(land.dtype)


def main(folder, matches, vise, original, land, floor, out, keep, *more):
    import ls_drawn as D
    import ls_rage9 as L
    _, ZDR = L.tools(vise)
    files = pickle.load(open(matches, 'rb'))['files']
    q, old = np.load(land), np.load(original)
    z, true, x0, y0 = q['z'], old['z'], int(q['x0']), int(q['y0'])
    assert z.shape == true.shape and (x0, y0) == (int(old['x0']), int(old['y0']))
    on, gone = np.zeros(z.shape, bool), 0
    for f, groups in sorted(files.items()):
        if not any(o and FAR.match(max(o, key=o.get)[1]) for _, ps in groups for _, o, _ in ps):
            continue
        raw = open(f'{folder}/{f}', 'rb').read()
        r = ZDR.Resource(raw[16:], struct.unpack_from('<I', raw, 8)[0] & 0x7FFFFFF0)
        gfx, n = bytearray(r.gfx), 0
        ptr = [r.sp(r.sp(0x30) + 8 * i) for i in range(struct.unpack_from('<H', r.sys, 0x38)[0])] if f.endswith('.zdd') else [0]
        assert len(ptr) == len(groups), f
        for p, (place, parts) in zip(ptr, groups):
            parts = iter(parts)
            for m in next((x for x in ZDR.Drawable(r, p).lods if x), []):
                for g in m.geometries:
                    span = slice(g.ib.data, g.ib.data + g.ib.count * g.ib.stride)
                    t = D.corners(bytes(r.gfx[span]))
                    pos = next((o for slot, o, _, _ in g.slots if slot == 0), None)
                    if len(t) < 2 or pos is None:
                        continue
                    was = next(parts)[1]
                    if place is None or not was or not FAR.match(max(was, key=was.get)[1]):
                        continue
                    c = points((D.positions(r.gfx, g.vb.data, D._vertices(g), pos) + place)[t])
                    i, j = np.rint(c[:, 1] - y0).astype(int), np.rint(c[:, 0] - x0).astype(int)
                    if np.median(np.abs(c[:, 2] - true[i, j])) > NEAR_TRUE:
                        print('   left alone, not at the original ground:', f, max(was, key=was.get)[1], round(float(np.median(c[:, 2] - true[i, j])), 1), 'm')
                        continue
                    on[i, j] = True
                    gfx[span] = bytes(len(gfx[span]))          # every triangle becomes one point: nothing is drawn
                    n += 1
        gone += n
        if n:
            print('  ', f, n, 'parts')
        if n and 'write' in more:
            os.makedirs(keep, exist_ok=True)
            if not os.path.exists(f'{keep}/{f}'):
                shutil.copy2(f'{folder}/{f}', f'{keep}/{f}')
            with open(f'{folder}/{f}.tmp', 'wb') as o:
                o.write(raw[:16] + bytes(r.sys) + bytes(gfx))
            os.replace(f'{folder}/{f}.tmp', f'{folder}/{f}')
    rows, cols = np.flatnonzero(on.any(1)), np.flatnonzero(on.any(0))
    box = np.s_[rows[0] - 16:rows[-1] + 17, cols[0] - 16:cols[-1] + 17]
    new = z.copy()
    new[box] = raised(z[box], true[box], on[box], np.load(floor, mmap_mode='r')[box])
    d = new - z
    print(gone, 'parts', 'taken out;' if 'write' in more else '(nothing written);', int(on.sum()), 'm2 under them; land changed on', int((np.abs(d) > .01).sum()), 'm2, up by',
          np.percentile(d[on], [10, 50, 90, 100]).round(2), 'lowest change', round(float(d.min()), 2), '; box x', x0 + int(cols[0]), x0 + int(cols[-1]), 'y', y0 + int(rows[0]), y0 + int(rows[-1]))
    np.savez(out, z=new, **{k: q[k] for k in q.files if k != 'z'})


if __name__ == '__main__':
    main(*sys.argv[1:])

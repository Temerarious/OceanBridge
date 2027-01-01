"""Makes the soils of finished blended ground run into each other. With the usual softness the strongest soil wins almost everywhere, and hills look like camouflage cloth.

usage: ls_soft_edges.py <softness, such as 0.95> <undo.json> [write | undo] <folder> [<folder> ...]
Only the four softness settings of each ground material change, in place; what stood there before is kept in undo.json."""
import concurrent.futures
import glob
import json
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ls_ground_paint import FAMILY, S0

SOFTNESS = 96 * 4                       # four settings, one per soil


def spots(s, library, family=FAMILY, setting=16 + SOFTNESS):
    """where one setting (the softness) of each material of a family (the ground) stands; a library holds several models"""
    def lead(o):
        v = struct.unpack_from('<Q', s, o)[0] if o is not None and 0 <= o <= len(s) - 8 else 0
        return v - S0 if S0 <= v < S0 + len(s) else None
    models = [0]
    if library:
        table = lead(0x30)
        models = [lead(table + 8 * i) for i in range(struct.unpack_from('<H', s, 0x38)[0])] if table is not None else []
    out = set()
    for m in models:
        group = lead(m + 0x10) if m is not None else None
        table = lead(group + 0x10) if group is not None else None
        for k in range(struct.unpack_from('<H', s, group + 0x18)[0] if table is not None else 0):
            h = lead(table + 8 * k)
            if h is not None and struct.unpack_from('<I', s, h)[0] == family and lead(h + 8) is not None:
                out.add(lead(h + 8) + setting)
    return sorted(out)


def look(f):
    """the places in the file (counted from its start) and the values there"""
    with open(f, 'rb') as h:
        head = h.read(16)
        s = h.read(struct.unpack_from('<I', head, 8)[0] & 0x7FFFFFF0)
    return [(16 + a, struct.unpack_from('<4f', s, a)) for a in spots(s, f.endswith('.zdd'))]


def put(f, values):
    with open(f, 'r+b') as h:
        for at, v in values:
            h.seek(at)
            h.write(struct.pack('<4f', *v))


def main(soft, undo, *rest):
    soft, do = float(soft), rest[0] if rest and rest[0] in ('write', 'undo') else ''
    folders = rest[1:] if do else rest
    old = json.load(open(undo)) if os.path.exists(undo) else {}
    files = [f.replace('\\', '/') for d in folders for f in sorted(glob.glob(d + '/*.zd[rd]'))]
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        found = dict(zip(files, pool.map(look, files)))
    key = lambda f: '/'.join(f.split('/')[-2:])
    change = {}
    for f, at in found.items():
        if do == 'undo':
            new = [(a, v) for a, v in old.get(key(f), [])]
            if [a for a, _ in new] != [a for a, _ in at] and new:
                raise ValueError(f'{key(f)} was made anew since: nothing put back')
        else:
            odd = [v for _, v in at if not all(0 <= x <= 1 for x in v)]
            if odd:
                raise ValueError(f'{key(f)} has no softness where it should stand: {odd[0]}')
            new = [(a, (soft,) * 4) for a, _ in at]
        if any(struct.pack('<4f', *v) != struct.pack('<4f', *w) for (_, v), (_, w) in zip(new, at)):
            change[f] = new
            if do != 'undo':
                old.setdefault(key(f), at)
    if do == 'write':                           # what stood there is safe before anything changes
        with open(undo + '.tmp', 'w') as h:
            json.dump(old, h)
        os.replace(undo + '.tmp', undo)
    if do:
        for f, new in change.items():
            put(f, new)
    print(len(files), 'files,', sum(map(len, found.values())), 'ground materials;', len(change), 'files', do or 'would change')


if __name__ == '__main__':
    main(*sys.argv[1:])

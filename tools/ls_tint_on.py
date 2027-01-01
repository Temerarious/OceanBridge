"""Makes the tints of the building material show. The three colour numbers of a material (40 to 42) do nothing while number 39 is 0:
seen in the game with red test pieces. All our colour matching wrote the three numbers only, so walls, rock and lawns showed their bare pictures.

usage: ls_tint_on.py <undo.json> [write | undo] <folder> [<folder> ...]
Only number 39 changes, from 0 to 1, in place, and only where a material has a tint. undo.json keeps the places, file by file."""
import concurrent.futures
import glob
import json
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ls_rage9 import BUILDING_SHADER, CONST_AT
from ls_soft_edges import spots

SWITCH = 39                             # the three numbers of the tint follow it
PLAIN = .985                            # a tint this close to white changes nothing


def look(f):
    """places of the switches that are off although the material has a tint, counted from the start of the file"""
    with open(f, 'rb') as h:
        head = h.read(16)
        s = h.read(struct.unpack_from('<I', head, 8)[0] & 0x7FFFFFF0)
    out = []
    for at in spots(s, f.endswith('.zdd'), BUILDING_SHADER, CONST_AT + 4 * SWITCH):
        on, *tint = struct.unpack_from('<4f', s, at)
        if on == 0 and all(0 <= t <= 1 for t in tint) and min(tint) < PLAIN:
            out.append(16 + at)
    return out


def put(f, places, now, value):
    """sets the numbers at the places; refuses the file if one of them is not what it should be"""
    with open(f, 'r+b') as h:
        for at in places:
            h.seek(at)
            if struct.unpack('<f', h.read(4))[0] != now:
                raise ValueError(f'{f}: not the file that was changed')
        for at in places:
            h.seek(at)
            h.write(struct.pack('<f', value))


def main(undo, *rest):
    do = rest[0] if rest and rest[0] in ('write', 'undo') else ''
    folders = rest[1:] if do else rest
    key = lambda f: '/'.join(f.split('/')[-2:])
    old = json.load(open(undo)) if os.path.exists(undo) else {}
    files = [f.replace('\\', '/') for d in folders for f in sorted(glob.glob(d + '/*.zd[rd]'))]
    if do == 'undo':
        todo = [f for f in files if key(f) in old]
        for f in todo:
            put(f, old[key(f)], 1, 0)
            del old[key(f)]
    else:
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            found = {f: p for f, p in zip(files, pool.map(look, files)) if p}
        todo = list(found)
        print(sum(map(len, found.values())), 'tinted materials with the switch off')
        if do:
            for f in todo:
                old[key(f)] = sorted({*old.get(key(f), []), *found[f]})
            save(undo, old)             # before the first file changes
            for f in todo:
                put(f, found[f], 0, 1)
    if do == 'undo':
        save(undo, old)
    print(len(files), 'files,', len(todo), do or 'would change')


def save(path, what):
    with open(path + '.tmp', 'w') as h:
        json.dump(what, h)
    os.replace(path + '.tmp', path)


if __name__ == '__main__':
    main(*sys.argv[1:])

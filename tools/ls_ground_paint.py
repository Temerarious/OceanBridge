"""Gives finished land tiles the usual settings of the game's own ground, and its edge noise and mask. The settings the tiles were made with come from one piece of the game: under other pictures its second soil turns white.

usage: ls_ground_paint.py <ground-paint.json> <folder of tiles> <undo.json> [write | undo]
Only the material changes, in place; what stood there before is kept in undo.json."""
import base64
import glob
import json
import os
import struct
import sys

S0, FAMILY, SETTINGS = 0x50000000, 0x360E396B, 736
OWN_COLOUR = slice(480, 496)            # whether the points' own colours count: stays as the tile has it


def materials(s):
    """where the ground materials of a file with one model start: [(settings, {place: its picture})]"""
    def lead(o):
        v = struct.unpack_from('<Q', s, o)[0] if 0 <= o <= len(s) - 8 else 0
        return v - S0 if S0 <= v < S0 + len(s) else None
    group = lead(0x10)
    if group is None or lead(group + 0x10) is None:
        return []
    out = []
    for k in range(struct.unpack_from('<H', s, group + 0x18)[0]):
        h = lead(lead(group + 0x10) + 8 * k)
        if h is None or struct.unpack_from('<I', s, h)[0] != FAMILY or lead(h + 8) is None:
            continue
        a, pictures = lead(h + 8) + 16, {}
        for i in range(23):
            way = lead(a + SETTINGS + 8 * i)
            name = way is not None and lead(way + 0x30)
            if name:
                pictures[i] = name - 16         # its long number stands 24 on, the short one 8 on
        out.append((a, pictures))
    return out


def painted(s, usual):
    """the file's first part with the usual settings and extra pictures, or None if it has no such ground"""
    s, found = bytearray(s), materials(s)
    new = struct.pack('<184f', *usual['settings'])
    for a, pictures in found:
        own = bytes(s[a:a + SETTINGS][OWN_COLOUR])
        s[a:a + SETTINGS] = new
        s[a + OWN_COLOUR.start:a + OWN_COLOUR.stop] = own
        for place, (long, short) in usual['places'].items():
            at = pictures[int(place)]
            if at in [v for k, v in pictures.items() if k != int(place)]:
                raise ValueError('two places share one picture record')
            struct.pack_into('<Q', s, at + 24, long)
            struct.pack_into('<I', s, at + 8, short)
    return bytes(s) if found else None


def main(usual, folder, undo, do=''):
    usual = json.load(open(usual))
    old = json.load(open(undo)) if os.path.exists(undo) else {}
    n = 0
    todo = []
    for f in sorted(glob.glob(folder + '/*.zdr')):
        name = os.path.basename(f)
        with open(f, 'rb') as h:
            head = h.read(16)
            s = h.read(struct.unpack_from('<I', head, 8)[0] & 0x7FFFFFF0)
        if do == 'undo':
            new = bytearray(s)
            for at, b in old.get(name, []):
                b = base64.b64decode(b)
                new[at:at + len(b)] = b
            new = bytes(new)
        else:
            new = painted(s, usual)
        if new is None or new == s:
            continue
        n += 1
        if do != 'undo' and name not in old:
            spots = [(a, SETTINGS) for a, _ in materials(s)] + [(p[int(k)], 32) for _, p in materials(s) for k in usual['places']]
            old[name] = [(at, base64.b64encode(s[at:at + size]).decode()) for at, size in spots]
        todo.append((f, new))
    if do == 'write':                           # what stood there is safe before anything changes
        with open(undo + '.tmp', 'w') as h:
            json.dump(old, h)
        os.replace(undo + '.tmp', undo)
    if do in ('write', 'undo'):
        for f, new in todo:
            with open(f, 'r+b') as h:
                h.seek(16)
                h.write(new)
    print(n, 'tiles', do or 'would change')


if __name__ == '__main__':
    main(*sys.argv[1:])

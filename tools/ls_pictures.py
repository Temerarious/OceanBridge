"""Which pictures each of our add-on models needs, as the list of AtlasVI Loader ("V <model> <picture> ...").

usage: ls_pictures.py <VISE scripts> <mods/stream/addon> <out list>
The game asks for a model's pictures only when the model comes out of one of its own packs; for ours the loader reads this list."""
import glob
import os
import struct
import sys

S0 = 0x50000000
MOST = 480                # the loader passes over a longer line without a word, and the file gets no pictures at all


def pictures(raw):
    size = struct.unpack_from('<I', raw, 8)[0] & 0x7FFFFFF0
    s = raw[16:16 + size]
    u8 = lambda o: struct.unpack_from('<Q', s, o)[0] if 0 <= o <= len(s) - 8 else 0
    lead = lambda o: u8(o) - S0 if S0 <= u8(o) < S0 + len(s) else None
    out, starts = [], [0]
    n = struct.unpack_from('<H', s, 0x38)[0] if len(s) > 0x3A else 0
    if u8(0x18) == 1 and n and lead(0x30) is not None:   # a dictionary: all its models, since the game asks once for the whole file
        starts = [lead(lead(0x30) + 8 * k) for k in range(n)]
    for at in starts:
        first = None if at is None else lead(at + 0x10)  # the model's materials
        if first is None:
            continue
        n, rows = struct.unpack_from('<H', s, first + 0x18)[0], lead(first + 0x10)
        for k in range(n):
            h = lead(rows + 8 * k)
            ways = h is not None and lead(h + 0x10)
            if not ways:
                continue
            for i in range(64):
                v = u8(ways + 8 * i)
                if v and not S0 <= v < S0 + len(s):
                    break
                w = lead(ways + 8 * i)
                name = w is not None and lead(w + 0x30)
                if name and u8(name + 8) and u8(name + 8) not in out:
                    out.append(u8(name + 8))
    return out


def main(vise, addon, out):
    sys.path.insert(0, vise + '/stream-prop')
    from rhash import mm3_64
    lines, common = [], set()
    for f in sorted(glob.glob(addon + '/*/*.zdr') + glob.glob(addon + '/*/*.zdd')):
        p = pictures(open(f, 'rb').read())
        if len(p) > MOST:
            print('TOO MANY PICTURES', os.path.basename(f), len(p), 'only the first', MOST, 'are listed')
            p = p[:MOST]
        if p:
            lines.append('V %016x ' % mm3_64(os.path.basename(f)[:-4]) + ' '.join('%016x' % v for v in p))
            common.update(p)
        print(os.path.basename(f), len(p)) if len(lines) in (1, 40, 200) or not p else None
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    first = lines[-1].split()[2]
    open(out, 'w', newline='\n').write('# made by tools/ls_pictures.py\nU %s\n' % first + '\n'.join(lines) + '\n')
    print(len(lines), 'models', len(common), 'different pictures, longest line', max(map(len, lines)))


if __name__ == '__main__':
    main(*sys.argv[1:])

"""ls_low.py <addons folder> <stream addon folder>: writes each model's lowest point (from the model lists) into the placement files.
The game makes an object with its lowest point at the height asked for; knowing it, the plugin can ask for the right height at once."""
import glob
import json
import os
import struct
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
R = os.environ['OB_REF'] + '/ref/VISE/scripts/stream-prop'
sys.path.insert(0, R)


def lows(path):
    import map_types as mt
    m = mt.Meta(open(path, 'rb').read()[16:])
    arr, ptrs = mt._archetypes(m)
    lo, out = m.field('CBaseArchetypeDef', 'bbMin'), {}
    for q in ptrs:
        at = m.where(q, 136)
        single, group = struct.unpack_from('<Q', m.s, at + 32)[0], struct.unpack_from('<Q', m.s, at + 24)[0]
        z = struct.unpack_from('<3f', m.s, at + lo)[2]
        for h in (single, group):
            if h:
                out[h] = z
    return out


if __name__ == '__main__':
    low = {}
    for f in glob.glob(sys.argv[2] + '/*/*.ztyp'):
        low.update(lows(f))
    for f in sorted(glob.glob(sys.argv[1] + '/*.json')):
        j = json.load(open(f))
        n = 0
        for p in j.get('props', []):
            z = low.get(int(p['visual_hash64'], 16))
            if z is not None:
                p['low'] = round(z, 4)
                n += 1
        if n:
            json.dump(j, open(f + '.new', 'w'), indent=1)
            os.replace(f + '.new', f)
        print(os.path.basename(f), n, 'of', len(j.get('props', [])))

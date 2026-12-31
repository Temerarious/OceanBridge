"""The moulds for ls_soft_ground.py: the game's ground material with every four of six soils, and with the points' own colour switched on.

usage: ls_soft_moulds.py <AtlasVI source/builder> <folder with the game files that moulds.py reads> <sets.json: ground pictures that belong together> <out folder>"""
import itertools
import json
import os
import struct
import sys

# pictures from the pools that every place of the map has at hand
PICK = dict(green='2677B523704E9EFA', dry='890EA6E19E03B29E', dirt='4DBD264EF25F1F6B', stone='B5EEC131EEC1AEA4', sand='E9F377641C7C368B', tarmac='E05858967306C588')
PLACES = (9, 5, 11), (12, 0, 10), (13, 1, 7), (14, 4, 15)      # where the colour, height and facing of the four soils stand
OWN_COLOUR = range(120, 124)


def main(builder, source, sets, out):
    sys.path.insert(0, builder)
    import moulds as M

    def read(_, __, name):
        f = [os.path.join(d, x) for d, _, names in os.walk(f'{source}/{name}') for x in names]
        with open(f[0], 'rb') as h:
            return h.read()
    known = {'%016X' % s['set'][0][0]: s['set'] for s in reversed(json.load(open(sets)))}
    p = M.ground_paint(read)
    c = list(struct.unpack('<184f', p['settings']))
    for i in OWN_COLOUR:
        c[i] = 1.0
    p['settings'] = struct.pack('<184f', *c)
    raw = read(0, 0, M.SHELL[1])
    for use in itertools.combinations(PICK, 4):
        places = dict(M.PLACES)
        for at, soil in zip(PLACES, use):
            for k, picture in zip(at, known[PICK[soil]]):
                places[k] = tuple(picture)
        M.keep(f'{out}/' + '-'.join(use), *M.piece(raw, p, places), p)


if __name__ == '__main__':
    main(*sys.argv[1:])

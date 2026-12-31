"""The moulds for ls_soft_ground.py: the game's ground material with every four of its soils, and with the points' own colour switched on.

usage: ls_soft_moulds.py <AtlasVI source/builder> <folder with the game files that moulds.py reads> <sets.json: ground pictures that belong together> <out folder> <ground-paint.json: the usual settings of the game's own ground, its edge noise and mask, and the pictures of the rocks>"""
import itertools
import json
import os
import struct
import sys

# pictures from the pools that every place of the map has at hand
PICK = dict(tarmac='E05858967306C588', green='2677B523704E9EFA', dry='890EA6E19E03B29E', dirt='4DBD264EF25F1F6B', stone='B5EEC131EEC1AEA4', sand='E9F377641C7C368B', concrete='84FBBFDB75B9B3C7')
PLACES = (14, 4, 15), (12, 0, 10), (9, 5, 11), (13, 1, 7)      # where the colour, height and facing of the four soils stand, in the order of a point's shares (seen in the game, 31 Dec)
OWN_COLOUR = *range(100, 104), *range(120, 124)               # 100 to 103: whether the points' colour counts, for each of the four soils (the game's usual: only the first and the last)


def main(builder, source, sets, out, usual):
    sys.path.insert(0, builder)
    import moulds as M

    def read(_, __, name):
        f = [os.path.join(d, x) for d, _, names in os.walk(f'{source}/{name}') for x in names]
        with open(f[0], 'rb') as h:
            return h.read()
    known = {'%016X' % s['set'][0][0]: s['set'] for s in reversed(json.load(open(sets)))}
    p = M.ground_paint(read)
    usual = json.load(open(usual))
    c = list(usual['settings'])                 # those of one piece alone turn its second soil white under other pictures
    for i in OWN_COLOUR:
        c[i] = 1.0
    p['settings'] = struct.pack('<184f', *c)
    raw = read(0, 0, M.SHELL[1])
    kinds = {k: known[v] for k, v in PICK.items()} | usual.get('soils', {})
    for use in itertools.combinations(kinds, 4):
        places = dict(M.PLACES) | {int(k): tuple(v) for k, v in usual['places'].items()}
        for at, soil in zip(PLACES, use):
            for k, picture in zip(at, kinds[soil]):
                places[k] = tuple(picture)
        M.keep(f'{out}/' + '-'.join(use), *M.piece(raw, p, places), p)


if __name__ == '__main__':
    main(*sys.argv[1:])

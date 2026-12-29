"""Exports what ls_export.py leaves out: small pieces, awnings and railings of the districts, and doors, gates, fences and rails from GTA V's shared props.

usage: ls_export_more.py <openrage> <GTA V> <work> <placed.json> <name> x0 y0 x1 y1 (world)  ->  <work>/glb/*.glb and <work>/blocks_<name>.json"""
import concurrent.futures as cf
import glob
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import convert_ls_rage9 as C  # noqa: E402

WANT = re.compile('door|gate|garage|shutter|roller|fnc|fence|rail|stair|step|ladder|grille|hatch')
NOT = re.compile('cablemesh|emissive|_em[a-e]?$|hedge|hdge|fur|seabed|reflprox|_uw|fizz|ovly|decal|tree|bush|weed|water|_lod|slod|glow|clothes_rail|skate|litter|night')


class A:
    pass


if __name__ == '__main__':
    a, t0 = A(), time.time()
    a.openrage, a.gtav, work, placed, name = sys.argv[1:6]
    box = [float(v) for v in sys.argv[6:10]]
    have = {os.path.basename(f)[:-4] for f in glob.glob(work + '/glb/*.glb')}
    known = {m[0] for f in glob.glob(work + '/blocks_*.json') if not f.endswith(f'blocks_{name}.json') for ms in json.load(open(f)).values() for m in ms}
    need = {}
    for _, _, n, kind, p, lod in json.load(open(placed)):
        if n in known or 'Mlo' in kind or NOT.search(n) or lod not in ('LODTYPES_DEPTH_HD', 'LODTYPES_DEPTH_ORPHANHD'):
            continue
        if box[0] < p[0] + 10520 < box[2] and box[1] < p[1] - 1320 < box[3] and (not re.match('prop|p_', n) or WANT.search(n)):
            need.setdefault(n, []).append(p)
    with cf.ThreadPoolExecutor(8) as th:
        packs = [f'{root}/{f}' for _, root, _ in C.DISTRICTS for f, _ in C.ls(a, root) if f.endswith('.rpf') and 'metadata' not in f]
        todo = [f'{x}/levels/gta5/props' for x in ('x64c.rpf', 'x64d.rpf', 'x64e.rpf', 'x64f.rpf', 'x64g.rpf')]
        for _ in range(3):
            got = list(zip(todo, th.map(lambda d: C.ls(a, d), todo)))
            todo = [f'{d}/{f}' for d, fs in got for f, _ in fs if '.' not in f]
            packs += [f'{d}/{f}' for d, fs in got for f, _ in fs if f.endswith('.rpf')]
        at = {}
        for r, fs in zip(packs, th.map(lambda r: C.ls(a, r), packs)):
            for f, _ in fs:
                if f[-4:].lower() in ('.ydr', '.yft') and f[:-4].lower() in need:
                    at.setdefault(f[:-4].lower(), f'{r}/{f}')
        jobs = [(n, p) for n, p in at.items() if n not in have]
        print(len(packs), 'archives;', len(need), 'wanted,', len(at), 'found,', len(jobs), 'to export', round(time.time() - t0), 's', flush=True)
        list(th.map(lambda j: C.sh([a.openrage, '--game', a.gtav, 'model', j[1], '-o', f'{work}/glb/{j[0]}.glb']), jobs))
    ok = {n: p for n, p in at.items() if os.path.exists(f'{work}/glb/{n}.glb')}
    json.dump({'more': [[n, p, need[n]] for n, p in ok.items()]}, open(f'{work}/blocks_{name}.json', 'w'))
    print(len(ok), 'kinds at', sum(len(need[n]) for n in ok), 'places;', len(at) - len(ok), 'failed; not found:', sorted(set(need) - set(at))[:12], round(time.time() - t0), 's')

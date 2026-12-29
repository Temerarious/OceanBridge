"""Lists every GTA V building model of Los Santos with its places, and exports each once as .glb (what is there already is kept).

usage: ls_export.py <openrage> <GTA V folder> <work folder> [districts, comma separated]
Writes <work>/blocks_<district>.json: {block: [[model, archive path, [[x, y, z, qx, qy, qz, qw], ...]], ...]}"""
import concurrent.futures as cf
import json
import os
import sys
import time
import xml.etree.ElementTree as ET

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import convert_ls_rage9 as C  # noqa: E402


class A:
    pass


def places(a, root, meta, th):
    found = {}
    files = [f for f, _ in C.ls(a, f'{root}/{meta}') if f.lower().endswith('.ymap') and 'interior' not in f.lower() and 'milo' not in f.lower()]
    for rc, xml, _ in th.map(lambda f: C.sh([a.openrage, '--game', a.gtav, 'xml', f'{root}/{meta}/{f}']), files):
        if rc or not xml.strip().startswith('<'):
            continue
        for it in ET.fromstring(xml).findall('.//entities/Item'):
            n, p, r = (it.findtext('archetypeName') or '').strip().lower(), it.find('position'), it.find('rotation')
            if n and p is not None:
                q = [float(r.attrib.get(k, d)) for k, d in (('x', 0), ('y', 0), ('z', 0), ('w', 1))] if r is not None else [0, 0, 0, 1]
                found.setdefault(n, []).append([float(p.attrib[k]) for k in 'xyz'] + q)
    return found


if __name__ == '__main__':
    a = A()
    a.openrage, a.gtav, work = sys.argv[1:4]
    pick = set(sys.argv[4].split(',')) if len(sys.argv) > 4 else None
    os.makedirs(work + '/glb', exist_ok=True)
    t0 = time.time()
    with cf.ThreadPoolExecutor(8) as th:
        for d, root, meta in C.DISTRICTS:
            if pick and d not in pick:
                continue
            note = f'{work}/blocks_{d}.json'
            if os.path.exists(note):
                blocks = json.load(open(note))
            else:
                top = [f for f, _ in C.ls(a, root) if f.endswith('.rpf')]
                metas = [f for f in top if 'metadata' in f] or [meta]
                rpfs = [f for f in top if not any(k in f for k in ('metadata', 'occl', 'lod', 'instance'))]
                at = {}
                for m in metas:
                    for n, p in places(a, root, m, th).items():
                        at.setdefault(n, []).extend(p)
                blocks, seen = {}, set()
                for rpf, files in zip(rpfs, th.map(lambda r: C.ls(a, f'{root}/{r}'), rpfs)):
                    for f, size in files:
                        s = f[:-4].lower()
                        if not f.lower().endswith('.ydr') or size < 6 * 1024 or any(k in s for k in C.SKIP) or s in seen:
                            continue
                        p = at.get(s) or at.get(f'hash_{C.old.joaat32(s):08x}')
                        if p:
                            seen.add(s)
                            blocks.setdefault(rpf[:-4].lower(), []).append([s, f'{root}/{rpf}/{f}', p])
                json.dump(blocks, open(note, 'w'))
            jobs = [m for b in blocks.values() for m in b if not os.path.exists(f'{work}/glb/{m[0]}.glb')]
            print(f'[{time.time() - t0:6.0f}s] {d}: {len(blocks)} blocks, {sum(map(len, blocks.values()))} models, {len(jobs)} to export', flush=True)
            bad = sum(r[0] != 0 for r in th.map(lambda m: C.sh([a.openrage, '--game', a.gtav, 'model', m[1], '-o', f'{work}/glb/{m[0]}.glb']), jobs))
            print(f'[{time.time() - t0:6.0f}s] {d}: done, {bad} failed', flush=True)

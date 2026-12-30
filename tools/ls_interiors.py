"""Takes GTA V rooms (MLO) apart and puts everything where the room stands in the world: no loading, they are part of the city.

usage: ls_interiors.py <openrage> <GTA V> <work> <placed.json> <out folder> x0 y0 x1 y1 (world) name [name ...]
Models go to <work>/glb; writes <out>/blocks_int.json, <out>/rooms.json (doorways, floors, boxes in GTA V's world) and <out>/ybn/<name>.ybn"""
import concurrent.futures as cf
import json
import os
import re
import sys
import xml.etree.ElementTree as ET

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import convert_ls_rage9 as C  # noqa: E402

NOT = re.compile('ducttape|shads$|wallproxy|shadow|reflect|fakemirror|_lod$|emissive|_em$|glow|_vfx|collision')


def mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return [aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz]


def mat(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class A:
    pass


if __name__ == '__main__':
    a = A()
    a.openrage, a.gtav, work, placed, out = sys.argv[1:6]
    box, names = [float(v) for v in sys.argv[6:10]], sys.argv[10:]
    os.makedirs(out + '/ybn', exist_ok=True)
    os.makedirs(out + '/xml', exist_ok=True)
    G = [a.openrage, '--game', a.gtav]

    def find(n, ext):
        hits = re.findall(r'(\S+/%s\.(?:%s))\s*$' % (re.escape(n), ext.replace(',', '|')), C.sh(G + ['search', f'{n} ext:{ext}', '-n', '200'])[1], re.M | re.I)
        hits = [h for h in hits if '.rpf' in h]
        return sorted(hits, key=lambda h: (not h.startswith('x64'), len(h)))[0] if hits else None      # the plain game before its updates
    rooms, need, swing = [], {}, []
    for name in names:
        ybn = [y for y in (find(name, 'ybn'), find('hi@' + name, 'ybn')) if y]       # floor and walls; fine pieces
        rpf = ybn[0].rsplit('/', 1)[0]
        for y in ybn:
            C.sh(G + ['extract', y, '-o', out + '/ybn'])
        for f, _ in C.ls(a, rpf):
            if not f.endswith('.ytyp'):
                continue
            x = C.sh(G + ['xml', f'{rpf}/{f}'])[1]
            m = next((m for m in ET.fromstring(x).findall('.//Item[@type="CMloArchetypeDef"]') if m.findtext('name').lower() == name), None)
            if m is not None:
                break
        vec = lambda e, k: [float(e.find(k).attrib[c]) for c in ('xyzw' if k == 'rotation' else 'xyz')]
        E = [((e.findtext('archetypeName') or '').lower(), vec(e, 'position'), vec(e, 'rotation')) for e in m.findall('./entities/Item')]
        doors, inner = [], {}
        for p in m.findall('./portals/Item'):
            c = [[float(v) for v in re.split(r'[,\s]+', (i.text or '').strip())[:3]] for i in p.findall('./corners/*')]
            hang = [E[int(i)][0] for i in (p.findtext('attachedObjects') or '').split()]
            if '0' in (p.find('roomFrom').attrib['value'], p.find('roomTo').attrib['value']):
                doors.append((c, hang))
            else:
                inner.update({int(i): c for i in (p.findtext('attachedObjects') or '').split() if 'door' in E[int(i)][0] and 'safe' not in E[int(i)][0]})
        for d, y, n, kind, p, _ in json.load(open(placed)):
            if n != name or 'Mlo' not in kind or not (box[0] < p[0] + 10520 < box[2] and box[1] < p[1] - 1320 < box[3]):
                continue
            q, o = p[3:], np.array(p[:3])                    # a room keeps its turn as it is; other things keep the inverse
            R = mat(q)
            w = lambda v: (R @ np.array(v) + o).round(4).tolist()
            hung = {h for _, hs in doors for h in hs}
            within = []
            for x, (s, pos, rot) in enumerate(E):
                if NOT.search(s):
                    continue
                inv = mul(rot, [-q[0], -q[1], -q[2], q[3]])  # (room * thing) turned back
                if s in hung:
                    swing.append((s, len(need.setdefault(s, [])), R, o, [c for c, h in doors if s in h][0]))
                if x in inner and s not in hung:
                    within.append([s, len(need.setdefault(s, [])), [w(v) for v in inner[x]]])
                need.setdefault(s, []).append(w(pos) + inv)
            rooms.append(dict(inner=within, name=name, map=y, at=p, ybn=[os.path.basename(y) for y in ybn], low=vec(m, 'bbMin'), high=vec(m, 'bbMax'), doors=[dict(corners=[w(v) for v in c], hangs=h) for c, h in doors], hung=sorted(hung)))
    with cf.ThreadPoolExecutor(8) as th:
        at = dict(zip(need, th.map(lambda n: find(n, 'ydr,yft'), need)))
        list(th.map(lambda n: at[n] and not os.path.exists(f'{work}/glb/{n}.glb') and C.sh(G + ['model', at[n], '-o', f'{work}/glb/{n}.glb']), need))
    import ls_rage9 as L
    for s, i, R, o, c in swing:                              # doors stand open, into the room
        pts = np.concatenate([p[2] for p in L.model_parts(f'{work}/glb/{s}.glb')])
        q, k = need[s][i], np.array(c)
        T = mat([-q[3], -q[4], -q[5], q[6]])
        leaf = (T @ ((pts.min(0) + pts.max(0)) / 2))[:2]
        way = (R @ (k[-1] - k[0]))[:2]
        wlen = float(np.linalg.norm(way))
        if wlen < 1e-6:
            continue
        n = np.array([-way[1], way[0]]) / wlen
        mid = (R @ k.mean(0))[:2]
        n = n if n @ mid < 0 else -n                         # the room's zero point lies inside
        t = np.arctan2(leaf[0] * n[1] - leaf[1] * n[0], leaf @ n)
        t = np.clip(t, -np.radians(92), np.radians(92))
        need[s][i] = q[:3] + mul(q[3:], [0, 0, -np.sin(t / 2), np.cos(t / 2)])
        print('door', s, 'swings', round(float(np.degrees(t))), 'degrees; leaf', round(float(np.linalg.norm(leaf)) * 2, 2), 'm')
    ok = [n for n in need if at[n] and os.path.exists(f'{work}/glb/{n}.glb')]
    json.dump({'rooms': [[n, at[n], need[n]] for n in ok]}, open(out + '/blocks_int.json', 'w'))
    json.dump(rooms, open(out + '/rooms.json', 'w'), indent=1)
    print(len(rooms), 'rooms;', len(ok), 'kinds at', sum(len(need[n]) for n in ok), 'places; missing:', [n for n in need if n not in ok])
    for r in rooms:
        print(r['name'], np.round(r['at'][:3], 1).tolist(), 'ways out:', [(np.round(np.mean(d['corners'], 0), 2).tolist(), d['hangs']) for d in r['doors']])

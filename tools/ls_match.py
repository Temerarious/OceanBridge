"""Gives every GTA V picture of an area the Leonida material of the same kind, tinted to the picture's own colour.

usage: ls_match.py <ls_export folder> <leonida folder (leonida_pictures.py)> <stock.json> <out match.json> x0 y0 x1 y1 (world)
The kind comes from the picture's name, else from how it looks. Tint: numbers 40-42 of the shader, which stock models use as a colour."""
import collections
import glob
import hashlib
import io
import json
import os
import re
import struct
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import convert_ls_rage9 as C
import ls_buildings as B
import ls_rage9 as L

# kind: Leonida colour pictures (several: chosen by colour, else by name so that neighbours differ), metres per picture
KIND = {'plaster': ('sb_07_apt2 id_09_hangar_0 ap_11_s_termin sb_17_hotel_02', None), 'oldplaster': ('ap_02b_hangar_ bk_04_int_skyg', 3.0), 'concrete': ('id_20_building ap_02b_hangar_ sb_03_hotel_01', 3.5),
        'asphalt': ('sb_01_build1_m ap_12b_taxi_de', 3.0), 'slabs': ('sb_24_build1', 3.0), 'tiles': ('ap_11_s_termin', None), 'brick': ('sb_44b_decorba', 3.0), 'blocks': ('id_16_bld_04', 2.9),
        'planks': ('sb_05_newhot01 sb_01b_build4d', 3.0), 'ribbed': ('ap_04_walkway_', 3.0), 'siding': ('sb_43_sunbay_s', 3.0), 'panels': ('sb_04_newshops', 2.4), 'gravel': ('bk_04_building', 1.5),
        'grass': ('bk_04_ground_s', 3.1), 'soil': ('ap_04b_carpark', 3.0), 'sand': ('sb_14_sb14_b2_', 3.1), 'shutter': ('ap_13_chillerp', 3.1), 'glass': ('', 4.0)}
PICK = {'plaster': (147, 148, 164, 165), 'oldplaster': (133,), 'concrete': (103, 133, 130), 'asphalt': (28, 30), 'slabs': (132,), 'tiles': (166,), 'brick': (192,), 'blocks': (90,), 'planks': (175, 184),
        'ribbed': (95,), 'siding': (145,), 'panels': (159,), 'gravel': (137,), 'grass': (173,), 'soil': (42,), 'sand': (153,), 'shutter': (62,)}
SOFT = 85                                           # its gloss picture: even, rough, no metal
NAME = (('road|tarmac|asphalt|parking|freeway|feltroof|roof04|roof06b|concrete25|concrete31', 'asphalt'), ('sidewalk|pavement|paving|slab|promenade|alleycrack|beachbike|roof06|floortile|crossing', 'slabs'),
        ('grass|lawn|turf|cs4lay', 'grass'), ('mud|dirt|soil|woodchip|litter|rivchan', 'soil'), ('sand|beachhard|beachflot', 'sand'), ('gravel|shingle|grav', 'gravel'),
        ('brick|redtest|breeze|alleywall|wall11|wall12|rntg_wall|mlzc_wall', 'blocks'), ('pier|jetty|wood|plank|deck|board|timber|fence', 'planks'), ('cwroof|bhroof|dbroof|mbroof|vnroof|rooftile|tileroof|roof_tile|slate', 'siding'),
        ('metal|corrug|roof_00|hxd_roof|barnn|shed|garage|container', 'ribbed'), ('shutter|louv|vent|grill|railing', 'shutter'), ('glass|glaz|win_|window|_win', 'glass'), ('tile|floor', 'tiles'),
        ('ground|dockwall|seawall|sea_wall|boulder', 'concrete'), ('leaking|dirty_wall|plaster3|grung', 'oldplaster'), ('concrete|conc|bridge|freewa|kerb|cement|canal|marina|mc_wall', 'concrete'), ('wall|plaster|stucco|build|paint', 'plaster'))


def linear(c):
    c = np.asarray(c, float) / 255
    return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


def lies_on(P, Q):
    """share of the triangles P that lie flat on (at most 15 cm before) the triangles Q"""
    if not len(Q):
        return 0.0
    P = P[np.linspace(0, len(P) - 1, min(len(P), 40)).astype(int)].astype(float)
    Q = Q.astype(float)
    e1, e2 = Q[:, 1] - Q[:, 0], Q[:, 2] - Q[:, 0]
    nq = np.cross(e1, e2)
    nq /= np.maximum(np.linalg.norm(nq, axis=1, keepdims=True), 1e-9)
    hit = 0
    for t in P:
        n = np.cross(t[1] - t[0], t[2] - t[0])
        n /= max(np.linalg.norm(n), 1e-9)
        o = t.mean(0)
        flat = np.flatnonzero((np.abs(nq @ n) > .9) & (np.abs(((o - Q[:, 0]) * nq).sum(1)) < .15))
        if not len(flat):
            continue
        a, b, q = e1[flat], e2[flat], o - Q[flat, 0]
        aa, ab, bb, qa, qb = (a * a).sum(1), (a * b).sum(1), (b * b).sum(1), (q * a).sum(1), (q * b).sum(1)
        d = np.maximum(aa * bb - ab * ab, 1e-12)
        u, v = (bb * qa - ab * qb) / d, (aa * qb - ab * qa) / d
        hit += bool(((u > -.01) & (v > -.01) & (u + v < 1.01)).any())
    return hit / len(P)


def masked(n):
    """a colour picture and a mask picture in one name: the mask (soft edges) is lost in the export"""
    return n.endswith('_a') and len(n) > 12


def shared_file(n):
    """the picture of a name in the shared dictionaries; a masked one starts with the colour picture's name"""
    if n in FILES:
        return FILES[n]
    if masked(n):
        return next((FILES[n[:i]] for i in range(len(n) - 3, 5, -1) if n[:i] in FILES), None)


def one(j):
    s, n = j
    out = []
    try:
        from PIL import Image
        parts = L.model_parts(f'{WORK}/glb/{s}.glb')
        under = [q[2][q[5]] for q in parts if len(q[5]) and not masked(q[0].lower()) and not B.DROP.search(q[0].lower())]
        under = np.concatenate(under) if under else np.zeros((0, 3, 3))
        for name, img, pos, nrm, uv, t in parts:
            if B.HARD.search(name.lower()) or not len(t):
                continue
            k = hashlib.sha1(img).hexdigest() if img else name.lower()
            a = float(np.linalg.norm(np.cross(pos[t[:, 1]] - pos[t[:, 0]], pos[t[:, 2]] - pos[t[:, 0]]), axis=1).sum() / 2 * n)
            c = None
            src = io.BytesIO(img) if img else shared_file(name.lower())
            if src:
                px = np.asarray(Image.open(src).convert('RGBA').resize((32, 32)), float).reshape(-1, 4)
                on = px[:, 3] > 77
                c = [*px[on, :3].mean(0).tolist(), float(on.mean()), float(px[on, :3].std(0).mean())] if on.any() else [0, 0, 0, 0, 0]
            out.append((k, name.lower(), a, c, lies_on(pos[t], under) * a if masked(name.lower()) else 0.0))
    except Exception:
        pass
    return out


ROOMS = 'rooms' in sys.argv                          # indoors a dark thing is no window


def init(w):
    global WORK, FILES
    WORK = w
    FILES = {os.path.basename(f)[:-4].lower(): f.replace('\\', '/') for f in glob.glob(w + '/ytd/*/*.png')}


if __name__ == '__main__':
    work, leo, stock, dest = sys.argv[1:5]
    box = [float(v) for v in sys.argv[5:9]]
    models = collections.Counter()
    for f in glob.glob(work + '/blocks_*.json'):
        for ms in json.load(open(f)).values():
            for s, _, pl in ms:
                n = sum(box[0] - 200 < p[0] + B.OFFSET[0] < box[2] + 200 and box[1] - 200 < p[1] + B.OFFSET[1] < box[3] + 200 for p in pl)
                if n and not B.SKIP_MODEL.search(s):
                    models[s] += n
    init(work)
    pics = {}
    with ProcessPoolExecutor(8, initializer=init, initargs=(work,)) as ex:
        for o in ex.map(one, models.items(), chunksize=8):
            for k, n, a, c, on in o:
                e = pics.setdefault(k, [n, 0.0, c, 0.0])
                e[1] += a
                e[3] += on
    shared = json.load(open(work + '/colours.json'))
    mats = json.load(open(leo + '/materials.json'))
    glass = json.load(open(stock))[str(B.PALETTE['glass'])]
    plain = None
    table, ids, use, area, sheets = [], {}, {}, collections.Counter(), []
    p = mats[PICK['plaster'][0]]
    q = struct.unpack('<60f', bytes.fromhex(p['consts']))
    for i in range(125):                                # wall paint in 5 x 5 x 5 colours, for the sheets of parts
        c = [(i // 25 + 1) / 5, (i // 5 % 5 + 1) / 5, (i % 5 + 1) / 5]
        table.append(dict(dif=p['dif'], spec=p['spec'], bump=p['bump'], detail=p['detail'], kind='plaster', base=str(PICK['plaster'][0]), metres=p['metres'], tint=[round(x * x, 3) for x in c], ground=False, numbers={str(j): q[j] for j in (3, 46, 47)}))
    table.append(dict(dif=glass['dif'], spec=glass['spec'], bump=glass['bump'], detail=glass['detail'], kind='glass', base='glass', metres=4.0, tint=[1.0, 1.0, 1.0], ground=False, numbers={}))
    flat, files, soft = 0.0, {}, json.load(open(leo + '/materials.json'))[SOFT]['spec']
    for t in table[:125]:
        t['spec'] = soft
    for k, (n, a, c, on) in pics.items():
        if on > .5 * a:                                 # an overlay without its mask would be a hard patch
            use[k] = -1
            flat += a
            continue
        if c is None:
            c = [*shared[n][:4], 20.0] if n in shared else [*C.fallback_colour(n), 1.0, 20.0]
        if c[3] < .4:
            use[k] = -1
            continue
        rgb, spread = np.array(c[:3]), np.ptp(c[:3])
        ground = bool(re.search(B.GROUND, n))
        kind = next((v for w, v in NAME if re.search(w, n)), 'plaster')
        if kind == 'blocks' and rgb[0] - rgb[2] > 35:
            kind = 'brick'
        if kind == 'plaster' and not ROOMS and not B.NOGLASS.search(n) and rgb.mean() < 75 and (c[4] > 18 or rgb[2] >= rgb[0]):
            kind = 'glass'                              # a dark sheet of windows
        if (bool(re.fullmatch('[0-9a-f]{40}', k)) or shared_file(n)) and c[4] > (24 if bool(re.fullmatch('[0-9a-f]{40}', k)) else 18) and not ground and kind in ('plaster', 'glass', 'tiles', 'oldplaster'):
            files[k] = None if bool(re.fullmatch('[0-9a-f]{40}', k)) else shared_file(n)
            sheets.append(k)                            # windows, doors and walls on one sheet: looked at triangle by triangle
        if kind == 'glass':
            m, tint, metres = dict(dif=glass['dif'], spec=glass['spec'], bump=glass['bump'], detail=glass['detail'], consts=None), (1.0, 1.0, 1.0), KIND['glass'][1]
            base = 'glass'
        else:
            choice = PICK[kind]
            if kind == 'planks':
                i = min(choice, key=lambda i: ((np.array(mats[i]['mean']) - rgb) ** 2).sum())
            else:
                i = choice[int(hashlib.sha1(k.encode()).hexdigest(), 16) % len(choice)]
            m, metres, base = mats[i], KIND[kind][1] or mats[i]['metres'], i
            t = np.clip(linear(rgb) / np.maximum(linear(m['mean']), .003), .02, 1.0)
            tint = tuple((np.round(np.sqrt(t) * 10) / 10) ** 2)        # few steps, so that neighbours share a material
        key = base, tuple(round(float(x), 3) for x in tint), ground
        if key not in ids:
            ids[key] = len(table)
            q = struct.unpack('<60f', bytes.fromhex(m['consts'])) if m['consts'] else None
            table.append(dict(dif=m['dif'], spec=soft if kind in ('plaster', 'oldplaster', 'concrete', 'slabs', 'asphalt') else m['spec'], bump=m['bump'], detail=m['detail'], kind=kind, base=str(base), metres=metres, tint=key[1], ground=ground,
                              numbers={str(i): q[i] for i in (3, 46, 47)} if q else {}))
        use[k] = ids[key]
        area[kind] += a
    json.dump(dict(rooms=ROOMS, table=table, use=use, sheets=sheets, files={k: f for k, f in files.items() if f}, white=linear(p['mean']).tolist()), open(dest, 'w'))
    tot = sum(area.values())
    print(len(models), 'models', len(pics), 'pictures ->', len(table), 'tinted materials,', len(sheets), 'sheets', len(files), 'of them', sum(bool(f) for f in files.values()), f'shared; overlays left out {flat:.0f} m2;', ', '.join(f'{k} {v / tot:.0%}' for k, v in area.most_common()))

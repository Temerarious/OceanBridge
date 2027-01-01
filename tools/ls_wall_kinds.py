"""Gives every wall of the finished map the native material of the kind the wall was made of, in the wall's own colour.

The first conversion knew few kinds: most walls became one of four "plaster" pictures, two of which are sheets drawn for one certain
building. Here each part of a finished piece is matched to its picture in the old map (ls_old_pictures.py), the kind of that picture
comes from ls_wall_kinds.json (looked at by eye) or from its name, and the material is one of several of that kind, chosen by the
picture: the same wall looks the same everywhere, and different walls beside each other differ.
The new picture is laid out by metres on every flat wall; curved parts keep the layout they had.

usage: ls_wall_kinds.py <folder of pieces> <matches.pkl> <leonida materials.json> <VISE scripts> <keep the old files in> [write] [glass] [first=<folder>] [only names that start with this, ...]
glass: only parts that show window glass now
first: the files as they were when the matches were made, where parts were emptied since"""
import collections
import hashlib
import json
import os
import pickle
import re
import shutil
import struct
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
SHADER = 0xBCF03FC1
DIFFUSE, SHINE, BUMP, GRAIN = 0xC8E8C282, 0xC6F46E79, 0x1E77BF4C, 0x739E3D0D
MATT = (0x0484AE37E87F206E, 4276157906)
# kind: numbers of the native materials, metres that one picture covers, dull (keeps the matt shine picture)
KINDS = {
    'stucco': ((130, 141, 146, 164, 170, 113, 104, 147), 3.0, True), 'concrete': ((133, 103, 76, 130), 3.5, True),
    'panels': ((121, 166, 132), 3.2, True), 'brick': ((192,), 3.0, True), 'blocks': ((90,), 3.0, True),
    'ribbed': ((95, 159), 3.0, False), 'metal': ((70, 85, 48), 3.0, False), 'planks': ((175, 176, 184, 172), 3.2, True),
    'soil': ((42,), 3.0, True), 'glass': ((4,), 3.0, False)}
WRONG = {105, 119, 139, 144}                                  # made for one building or one small thing: never on a wall
GLASS = 4
PLAIN = {'stucco', 'concrete', 'brick', 'blocks', 'ribbed'}
MIXED = re.compile('win|mural|extras|door|page|_tp|sign|graf|detail|front|shop|store|build|bldg|trim|ledge|edge|top|overlay|decal|logo|_a$|_d$|lod|barrier|kerb|drip|leak|wall_0*5$|upper')
DARK = re.compile('gutter|tram_|trailer|taxiway|barncls|_grnd')   # dark things that were taken for panes of glass
GROUND = re.compile('road|roof|sidewalk|pavement|paving|ground|floor|grass|sand|beach|rock|cliff|boulder|mud|dirt|soil|carpet|bush|tree|leaf|leaves|asphalt|tarmac|slab|crossing|hffur')
NAME = (('win(?!g)|glass|glaz', None), ('gutter|tram_|trailer', 'metal'), ('taxiway|barncls|_grnd', 'concrete'), ('breezered|redtest|brick', 'brick'), ('breeze|alleywall|im_wall11|im_wall12|rntg_wall|mlzc_wall', 'blocks'),
        ('corr|corug|metalpanel|shutter|metalroof', 'ribbed'), ('metal|girder|steel|container|_hull|_ship', 'metal'), ('wood|plank|timber|jetty', 'planks'),
        ('tile|marble|granite', 'panels'), ('conc|bridge|dockwall|seawall|storm_?drain|riverchan|rivchan|_fw_|freeway|belly|kerb|cement|coastwal|pillar', 'concrete'),
        ('wall|plaster|stucco|paint|render', 'stucco'))
# things that are no walls but got a wall's sheet or window glass
OTHER = (('door|interior|drip|stain|curtain|sign', None), ('win(?!g)|solar', 'glass'), ('riverbed|track|gravel|dirt|mud|sand|soil', 'soil'), ('cons_ply', 'planks'),
         ('metroof|metalroof|lumberr|corig|portacabin', 'ribbed'),
         ('nonslip|pipe|refinery|satellite|aircon|irrigation|_trans_|sub_frame|gangwalk|beam|scafco|underroof|rust|conveyor', 'metal'),
         ('roof|patch|pav|court|steps|ledge|drain|_con_', 'concrete'))
LEFT = (('conblock|carpark|dockedge|ceiling|lichen|gr(?:ou)?nd', 'concrete'), ('canop|ramp|hangerdoor|rail', 'metal'))
BEHIND = re.compile('interior|door(?!_?frame)|curtain|_wet')   # glass, something seen through it, or standing water
CLEAR = .85                                                   # a part counts as matched when one old picture holds this much of it
SEEN = json.load(open(HERE + '/ls_wall_kinds.json')) if os.path.exists(HERE + '/ls_wall_kinds.json') else {}


def kind_of(name, seen=SEEN):
    """what the wall with this old picture was made of; None: not a wall, or not known"""
    if name in seen:
        return seen[name]
    if GROUND.search(name):
        return None
    return next((k for w, k in NAME if re.search(w, name)), None)


def other_kind(name):
    """the same for what is no wall"""
    return next((k for w, k in OTHER if re.search(w, name)), None)


def linear(c):
    c = np.asarray(c, float) / 255
    return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


def no_window(name, colour, seen=SEEN):
    """what a part shown as window glass really was, when its old picture is a sheet; None: a window, a mix of wall and windows, or not known"""
    if colour is None or BEHIND.search(name):
        return None
    if re.search('win(?!g)|glass|glaz', name) and not (name in seen and linear(colour) @ [.21, .72, .07] > .25):
        return None
    return kind_of(name, seen) or other_kind(name) or next((k for w, k in LEFT if re.search(w, name)), None)


def choose(name, kind, want, mats):
    """number of the native material; `want`: the colour the wall should have (linear)"""
    if kind == 'brick' and want[0] < 1.6 * want[2]:           # painted or grey bricks: a red picture cannot be tinted that way
        kind = 'blocks'
    these = KINDS[kind][0]
    if kind == 'planks':
        return kind, min(these, key=lambda i: float(((linear(mats[i]['mean']) - want) ** 2).sum()))
    light = [i for i in these if (linear(mats[i]['mean']) >= .8 * np.asarray(want)).all()]        # a tint only darkens
    if not light:
        light = [max(these, key=lambda i: sum(mats[i]['mean']))]
    return kind, light[int(hashlib.sha1(name.encode()).hexdigest(), 16) % len(light)]


def pieces(tris, n):
    """number of the connected piece each corner belongs to"""
    to = np.arange(n)
    while True:
        low = to[tris].min(1)
        new = to.copy()
        np.minimum.at(new, tris.reshape(-1), np.repeat(low, 3))
        new = new[new]
        if (new == to).all():
            return to
        to = new


def laid_out(p, tris, uv, metres):
    """texture coordinates by metres for every flat connected piece, level on walls; -> (coordinates, area done, area left as it was)

    `p`: corners in the map. A piece too long for the format's range gets the picture one and a half times or twice as large."""
    of = pieces(tris, len(p))
    c = of[tris[:, 0]]
    f = np.cross(p[tris[:, 1]] - p[tris[:, 0]], p[tris[:, 2]] - p[tris[:, 0]])
    a = np.linalg.norm(f, axis=1)
    m = np.stack([np.bincount(c, f[:, i], len(p)) for i in range(3)], 1)
    m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)
    bent = np.bincount(c, ((f * m[c]).sum(1) < .996 * a) & (a > 1e-4), len(p)) > 0
    m = m[of]                                                # per corner: where its piece faces
    lies = np.abs(m[:, 2]) > .7
    turn = np.radians(np.round(np.degrees(np.arctan2(m[:, 1], m[:, 0])), 1))
    u = np.where(lies, p[:, 0], np.cos(turn) * p[:, 1] - np.sin(turn) * p[:, 0])
    U = np.stack([u, np.where(lies, p[:, 1], -p[:, 2])], 1)
    todo, out = ~bent[of], uv.astype(float).copy()
    for size in (metres, 1.5 * metres, 2 * metres):
        T = U / size
        lo, hi = np.full((len(p), 2), np.inf), np.full((len(p), 2), -np.inf)
        np.minimum.at(lo, of, T)
        np.maximum.at(hi, of, T)
        k = np.rint((lo[of] + hi[of]) / 2)
        fits = todo & (np.maximum(hi[of] - k, k - lo[of]).max(1) <= 4)
        out[fits] = (T - k)[fits]
        todo &= ~fits
    left = (todo | bent[of])[tris[:, 0]]
    return out, float(a[~left].sum() / 2), float(a[left].sum() / 2)


def start(vise, folder, matches, mats, keep, write, first=None, panes=False):
    global DW, ZDR, D, FOLDER, MATCH, MATS, KEEP, WRITE, BY, FIRST, PANES
    FIRST, PANES = first, panes
    import ls_drawn as D
    import ls_rage9 as L
    DW, ZDR = L.tools(vise)
    FOLDER, KEEP, WRITE = folder, keep, write
    MATCH, MATS = pickle.load(open(matches, 'rb')), json.load(open(mats))
    BY = {m['dif'][0]: i for i, m in enumerate(MATS)}


def one(f):
    """changes one file; how many parts went from which material to which, the area that keeps its old layout, and all of it"""
    done, stiff, painted = collections.Counter(), 0.0, 0.0
    raw = open(f'{FOLDER}/{f}', 'rb').read()
    r = ZDR.Resource(raw[16:], struct.unpack_from('<I', raw, 8)[0] & 0x7FFFFFF0)
    gfx, was = bytearray(r.gfx), r.gfx
    if FIRST and os.path.exists(f'{FIRST}/{f}'):
        old = open(f'{FIRST}/{f}', 'rb').read()
        assert len(old) == len(raw), f
        was = ZDR.Resource(old[16:], struct.unpack_from('<I', old, 8)[0] & 0x7FFFFFF0).gfx
    at_all = [r.sp(r.sp(0x30) + 8 * i) for i in range(struct.unpack_from('<H', r.sys, 0x38)[0])] if f.endswith('.zdd') else [0]
    assert len(at_all) == len(MATCH['files'][f]), f
    for p, (place, parts) in zip(at_all, MATCH['files'][f]):
        if place is None:
            continue
        parts, d = iter(parts), ZDR.Drawable(r, p)
        shaders = r.sp(d.group + 16)
        for m in next((l for l in d.lods if l), []):
            for g, s in zip(m.geometries, m.shaders):
                t = D.corners(bytes(r.gfx[g.ib.data:g.ib.data + g.ib.count * g.ib.stride]))
                pos = next((o for slot, o, _, _ in g.slots if slot == 0), None)
                if pos is None or len(t) < 2 and len(D.corners(bytes(was[g.ib.data:g.ib.data + g.ib.count * g.ib.stride]))) < 2:
                    continue
                picture, old, area = next(parts)
                if len(t) < 2:
                    continue
                n = D._vertices(g)
                v = D.positions(r.gfx, g.vb.data, n, pos)
                h = r.sp(shaders + 8 * s)
                rec = DW.texture_records(r, h)
                if d.shader_names[s] != SHADER or r.sys[h + 0x39] or any(rec.get(k) is None for k in (DIFFUSE, SHINE, BUMP, GRAIN)):
                    continue
                assert ZDR.u64(r.sys, rec[DIFFUSE] + 8) == picture, f'{f}: the matches are older than the file'
                if PANES and BY.get(picture) != GLASS:
                    continue
                key, name = max(old, key=old.get) if old else (f, f)     # cut triangles have no match
                if old and old[key, name] < CLEAR * sum(old.values()):
                    continue
                now, kind = BY.get(picture), kind_of(name) if old else None
                rescued = kind is None and old and now in WRONG | {GLASS} and other_kind(name)
                if rescued == 'glass' and now == GLASS:
                    continue
                pane = no_window(name, MATCH['colours'].get(key)) if old and now == GLASS and key in MATCH['sheets'] else None
                rescued = pane or rescued
                kind = pane or kind or rescued or None
                if now is None:                                      # a picture of the old map: only plain walls, the rest shows windows, signs, paint
                    tri = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
                    size = np.linalg.norm(tri, axis=1)
                    if kind not in PLAIN or key in MATCH['sheets'] or key not in MATCH['colours'] or MIXED.search(name) or size[np.abs(tri[:, 2]) < .5 * size].sum() < .6 * size.sum():
                        continue
                if kind is None and now in WRONG:
                    kind = 'concrete'
                if kind is None or now == GLASS and not rescued and not DARK.search(name) and (key in MATCH['sheets'] or name not in SEEN and kind != 'concrete'):
                    continue
                at = r.sp(h + 8) + 8
                q = list(struct.unpack_from('<60f', r.sys, at))
                colour = MATCH['colours'].get(key)
                want = linear(MATS[now]['mean']) * q[40:43] if now is not None and (colour is None or key in MATCH['sheets'] and not (rescued and now == GLASS)) else linear(colour)
                kind, i = choose(name, kind, want, MATS)
                new, metres, dull = MATS[i], *KINDS[kind][1:]
                slot = next((x for x in g.slots if x[0] == 28), None)
                if slot and slot[3] == 38 and slot[2] == 4:
                    here = g.vb.data + slot[1]
                    uv = np.frombuffer(r.gfx, '<i2', 2 * n, here).reshape(-1, 2) / 32767 * 4
                    uv, good, left = laid_out(v + place, t, uv, metres)
                    painted, stiff = painted + good + left, stiff + left
                    gfx[here:here + 4 * n] = np.clip(np.rint(uv / 4 * 32767), -32767, 32767).astype('<i2').tobytes()
                for k, w in ((DIFFUSE, 'dif'), (SHINE, 'spec'), (BUMP, 'bump'), (GRAIN, 'detail')):
                    own, short = MATT if dull and w == 'spec' else new[w]
                    struct.pack_into('<Q', r.sys, rec[k] + 8, own)
                    struct.pack_into('<I', r.sys, rec[k] - 8, short)
                stock = struct.unpack('<60f', bytes.fromhex(new['consts']))
                q[3], q[44:48] = stock[3], stock[44:48]
                q[39] = 1.0                  # without it the tint does not show
                q[40:43] = np.clip(want / np.maximum(linear(new['mean']), .003), .02, 1.0).tolist()
                struct.pack_into('<60f', r.sys, at, *q)
                done[now, i] += 1
    if done and WRITE:
        os.makedirs(KEEP, exist_ok=True)
        if not os.path.exists(f'{KEEP}/{f}'):
            shutil.copy2(f'{FOLDER}/{f}', f'{KEEP}/{f}')
        with open(f'{FOLDER}/{f}.tmp', 'wb') as o:
            o.write(raw[:16] + bytes(r.sys) + bytes(gfx))
        assert os.path.getsize(f'{FOLDER}/{f}.tmp') == len(raw)
        os.replace(f'{FOLDER}/{f}.tmp', f'{FOLDER}/{f}')
    return done, stiff, painted


def main(folder, matches, mats, vise, keep, *more):
    only = tuple(m for m in more if m not in ('write', 'glass') and not m.startswith('first='))
    first = next((m[6:] for m in more if m.startswith('first=')), None)
    names = sorted(f for f in pickle.load(open(matches, 'rb'))['files'] if not only or f.startswith(only))
    total, files, stiff, painted = collections.Counter(), 0, 0.0, 0.0
    with ProcessPoolExecutor(8, initializer=start, initargs=(vise, folder, matches, mats, keep, 'write' in more, first, 'glass' in more)) as ex:
        for got, a, b in ex.map(one, names, chunksize=4):
            total.update(got)
            files, stiff, painted = files + bool(got), stiff + a, painted + b
    to = collections.Counter()
    for (_, i), n in total.items():
        to[i] += n
    print(len(names), 'files looked at,', sum(total.values()), 'parts in', files, 'files', 'changed;' if 'write' in more else '(nothing written);',
          f'{painted:.0f} m2, of which {stiff:.0f} m2 keep the old layout; parts per material', dict(to.most_common()))


if __name__ == '__main__':
    main(*sys.argv[1:])

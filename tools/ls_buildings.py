"""Everything that stands on the Los Santos land, merged into solid pieces for GTA VI.

usage: ls_buildings.py --work <ls_export folder> --land land.npz --tris <folder with tris_*.npz> --stock <stock.json + stock/> --donor-dir .. --donor-typ ..
                       --vise-scripts .. --atlas <AtlasVI builder> --mould .. --out .. --tmp .. [--box x0 y0 x1 y1 (world)]
The ground itself is left to ls_land.py: what lies on or under the land is dropped. Until our own pictures load, every material wears the
stock picture nearest to its colour. Each piece carries GTA V's own collision of its box of space (root + 0xC8)."""
import argparse
import glob
import hashlib
import io
import json
import os
import re
import shutil
import struct
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OFFSET = np.array([-10850.0, 9090.0, 0.0])         # where Los Santos lies in Leonida
CELL, MOST, SOLID_MOST, BYTES = 254, 20000, 40000, 1.0e6
FAR_OWN = 1.0                                       # with GTA V's own pictures: every face over 1 m2
FAR_MOST, FAR_AREA = 24000, 6.0                    # the skyline: the biggest faces of 512 m, drawn from far away
METRES = 4.0                                        # one picture covers this much wall
PALETTE = {'cream': 24, 'grey': 71, 'white': 88, 'pale': 25, 'tan': 39, 'wood': 50, 'glass': 65, 'gravel': 91, 'red': 92}
GROUND = 'rock|cliff|dirt|mud|sand|soil|canyon|terrain|earth|scrub|desert|hill'  # hillsides: the land already shows them
HINT = ((GROUND, 'gravel'), ('glass|window|glaz', 'glass'), ('wood|timber|plank|deck', 'wood'), ('gravel|shingle', 'gravel'))
DROP = re.compile('overlay|ovly|decal|weed|grass|hedge|flower|leaf|leaves|ivy|branch|tree|palm|plant|shadow|roadmark|roadblend|blend|damage|grime|graffiti|stain|dirtstreak|'
                  'cable|wire|uwrock|uwsand|seabed|lakebed|water|vbus|combi|_em$|emissive|light_?glow')
# with --match the real ground is drawn too: only what cannot be drawn is dropped, and layers only where they lie on something
NOGLASS = re.compile('ground|dock|seawall|sea_wall|boulder|rock|roof|kerb|road|tarmac|edge|trim|ledge|pipe|barrier|pillar|bridge|overlay')  # dark, but no windows
class Skip:
    """names that are not drawn, but for real things that only sound like them"""

    def __init__(self, word, real, never):
        self.word, self.real, self.never = word, real, never

    def search(self, s):
        return None if self.real.search(s) and not self.never.search(s) else self.word.search(s)


HARD = Skip(re.compile('refl.*prox|weed|hedge|flower|leaf|leaves|ivy|branch|tree|palm|plant|shadow|cable|wire|uwrock|uwsand|seabed|lakebed|(?<!hard)water(?!stain)|vbus|combi|_em$|emissive|light_?glow'),
            re.compile(r'uwsand|uwrock|uwater|lakebed|water_?tank|watertower|waterwheel|waterstorage|waterprotect|water0[67]_grp1|agrditch|leafdirt|leaflitter|treesurround|treehole|undertree|treebark|joshuatree|powerplant|cablespool|cable_?car|wire_?mesh|raserwire|barbedwire|signwires|hedge|branches_47|scrubleaf|watermo'),
            re.compile(r'hedge.*_a$|decal|emissive|shadow|waterdamage|seaweed'))
KEEP_MODEL = re.compile(r'water_?tank|water_?tower|_watert(_|$)|water0[67]_grp1|water(wheel|pipe|cooler|crate|_frame|_corpse|ingcan)|stepstowater|cablespool|cable_?(bld|rail|tarmac)|1_16_cable|lodge|[a-z]plant|plantmain|plantretain|nolod|fizz')


SKIP_MODEL = Skip(re.compile('refl_?prox|reflection|_uw|seabed|underwater|water|bus_|_weed|_hedge|_tree|_veg|foliage|decal|_ovr|overlay|_emi|_night'), KEEP_MODEL, re.compile('decal|overlay|_ovr|hedge|_uw|emissive|_emi|prop_plant|prop_cs_plant|leaf'))


MATCH = None                                        # --match: a table of ls_match.py in place of the nine materials
GROUPS = 14                                         # materials one donor model can hold


def start(a):
    global MATCH, OFFSET, MOST, SOLID_MOST, BYTES
    if a.get('offset') is not None:
        OFFSET = np.array(a['offset'], dtype=float)
    if a.get('most'):
        MOST = int(a['most'])
        if MOST > 20000:
            BYTES = 3.0e6
    if a.get('solid_most'):
        SOLID_MOST = int(a['solid_most'])
    if a.get('match'):
        MATCH = json.load(open(a['match']))
        MATCH['sheets'], MATCH['soft'] = set(MATCH['sheets']), set(MATCH.get('soft', ()))
    global A, L, DW, ZDR, LC, LL, DONORS, CONSTS, STOCK, MEAN, SHELL, Z0
    A = a
    import ls_collision as LC
    import ls_land as LL
    import ls_rage9 as L
    DW, ZDR = L.tools(a['vise_scripts'])
    from PIL import Image
    rows = json.load(open(os.path.join(a['stock'], 'stock.json')))
    STOCK = {n: {k: tuple(v) for k, v in rows[str(i)].items()} for n, i in PALETTE.items()}
    MEAN = {}
    for n, t in STOCK.items():
        d = os.path.join(a['stock'], 'stock', f'{t["dif"][0]:016X}')
        im = Image.open(os.path.join(d, os.listdir(d)[0])).convert('RGB').resize((32, 32))
        MEAN[n] = np.asarray(im, float).reshape(-1, 3).mean(0)
    global COLOURS
    COLOURS = json.load(open(a['work'] + '/colours.json'))
    q = np.load(a['land'])
    Z0 = q['z'], int(q['x0']), int(q['y0'])


def start_write(a):
    start(a)
    global DONORS, CONSTS, SHELL
    DONORS = []
    for f in sorted(glob.glob(a['donor_dir'] + '/*.#dr')):
        DONORS.append(L.Donor(f, DW, ZDR, bool(MATCH and MATCH.get('twin') is not None)))
    CONSTS = open(a['donor_dir'] + '/plain_consts.bin', 'rb').read()
    LL.setup(dict(atlas=a['atlas'], mould=a['mould'], land=a['land'], tmp=a['landtmp']))
    n = 128 + 32 + 1                                # a flat piece of concrete land: its bound is the mould for ours
    W = np.zeros((n, n, 4), np.uint8)
    W[..., 2:] = 255
    tmp = os.path.join(a['tmp'], str(os.getpid()))
    os.makedirs(tmp, exist_ok=True)
    SHELL = LL.solid(np.zeros((n, n), '<f4'), W, 128, 16, tmp)


def height(p):
    z, x0, y0 = Z0
    return z[np.clip(np.rint(p[..., 1] - y0).astype(int), 0, z.shape[0] - 1), np.clip(np.rint(p[..., 0] - x0).astype(int), 0, z.shape[1] - 1)]


def above(P, k=None):
    """which triangles are not the land itself: neither lying on it nor buried in it"""
    z, x0, y0 = Z0
    c = P.mean(1)
    here = (c[:, 0] > x0) & (c[:, 0] < x0 + z.shape[1]) & (c[:, 1] > y0) & (c[:, 1] < y0 + z.shape[0]) & (P[..., 2].max(1) > -2.5)
    d = P[..., 2] - height(P)
    if MATCH:                                       # the land gives way to these (ls_yield.py), basements included
        stray = (np.abs(c[:, :2] - OFFSET[:2]).max(1) < 200) & (d.max(1) < -25)   # pieces the game keeps round its zero point
        return ~stray & (c[:, 0] > x0) & (c[:, 0] < x0 + z.shape[1]) & (c[:, 1] > y0) & (c[:, 1] < y0 + z.shape[0]) & (P[..., 2].max(1) > -60)
    f = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    flat = np.abs(f[:, 2]) > .7 * np.linalg.norm(f, axis=1)
    if k is not None:
        on = np.array([m['ground'] for m in MATCH['table']])[k] if MATCH else k == list(PALETTE).index('gravel')
        here &= ~(on & (np.abs(d).max(1) < 6.0))
    return here & ~(d.max(1) < -.15) & ~(flat & (np.abs(d).max(1) < .8)) & ~(d.max(1) < .35)


def paint(name, img, seen={}):
    n = name.lower()
    if DROP.search(n):
        return None
    for w, c in HINT:
        if re.search(w, n):
            return c
    k = hashlib.sha1(img).digest() if img else n
    if k not in seen:
        from PIL import Image
        import convert_ls_rage9 as C
        if img:
            px = np.asarray(Image.open(io.BytesIO(img)).convert('RGBA').resize((32, 32)), float).reshape(-1, 4)
            on = px[:, 3] > 77
            c = px[on, :3].mean(0) if on.mean() > .4 else None
        elif n in COLOURS:
            c = np.array(COLOURS[n][:3]) if COLOURS[n][3] > .4 else None
        else:
            c = np.array(C.fallback_colour(name), float)
        seen[k] = None if c is None else min((m for m in MEAN if m not in ('glass', 'gravel', 'wood') and (m != 'red' or c[0] - max(c[1], c[2]) > 35)), key=lambda m: ((MEAN[m] - c) ** 2).sum())
    return seen[k]


def surfaces(P, tris):
    """number of the flat, connected surface each triangle belongs to"""
    f = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]).astype(float)
    f = np.rint(f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-9) * 20).astype(int) + 20
    key = tris.astype(np.int64) * 68921 + (f[:, 0] * 1681 + f[:, 1] * 41 + f[:, 2])[:, None]
    _, corner = np.unique(key, return_inverse=True)
    corner = corner.reshape(-1, 3)
    of = np.arange(len(tris))
    for _ in range(200):
        low = np.full(corner.max() + 1, len(tris))
        np.minimum.at(low, corner.ravel(), np.repeat(of, 3))
        new = low[corner].min(1)
        if (new == of).all():
            break
        of = new
    return of


def sheet(img, uv, name, P, tris, seen={}):
    """the look of each triangle from its own part of a sheet: dark or bluish glass, else wall paint of its colour"""
    k = img if isinstance(img, str) else hashlib.sha1(img).digest()
    if k not in seen:
        from PIL import Image
        import ls_match as M
        seen[k] = M.linear(np.asarray(Image.open(img if isinstance(img, str) else io.BytesIO(img)).convert('RGB').resize((128, 128), Image.BOX), float))
    px = seen[k]
    w = np.array([[a + .33, b + .33, 5.01 - a - b] for a in range(6) for b in range(6 - a)], float)
    at = np.nan_to_num(np.einsum('sk,tkc->tsc', w / w.sum(1, keepdims=True), uv.astype(float)))
    i = np.floor((at % 1.0) * 128).astype(int).clip(0, 127)
    c = px[i[..., 1], i[..., 0]]
    q = (c ** 2).mean((1, 2))
    c = c.mean(1)
    of = surfaces(P, tris)                              # both halves of a door look alike
    a = np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1).astype(float) + 1e-9
    w = np.bincount(of, a, len(of))
    c = np.stack([np.bincount(of, a * c[:, j], len(of)) for j in range(3)], 1)[of] / w[of][:, None]
    light = c.mean(1)
    q = np.bincount(of, a * q, len(of))[of] / w[of]
    busy = np.sqrt(np.maximum(q - light ** 2, 0)) > .45 * light   # frames, panes and curtains
    cool = (c[:, 0] < c[:, 2] * 1.35) & (c[:, 1] < c[:, 2] * 1.5) & ~((light > .06) & (c[:, 2] > 2.5 * c[:, 0]))   # not green or blue paint
    pane = cool & ((light < .055) | busy & (light < .20))
    if re.search('win|glass|glaz', name.lower()):
        pane |= cool & ((light < .22) | busy & (light < .45))
    if (NOGLASS.search(name.lower()) or MATCH.get('rooms')) and not re.search('win|glass|glaz', name.lower()):
        pane[:] = False
    g = (np.rint(np.sqrt(np.clip(c / np.array(MATCH['white']), 0, 1)) * 5).astype(int) - 1).clip(0, 4)
    return np.where(pane, 125, g[:, 0] * 25 + g[:, 1] * 5 + g[:, 2]).astype(np.uint16)


def turn(q):
    """GTA V keeps the inverse turn of a placed model"""
    x, y, z, w = q
    x, y, z = -x, -y, -z
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def clip(p, n, k):
    """cuts triangles along the borders of the cells, alike on both sides, so that no cell reaches past its own square"""
    if not len(p):
        return p, n, k
    for ax in (0, 1):
        done = []
        while len(p):
            lo, hi = p[..., ax].min(1), p[..., ax].max(1)
            line = (np.floor((lo + 2e-3) / CELL) + 1) * CELL
            over = hi > line + 2e-3
            done.append((p[~over], n[~over], k[~over]))
            p, n, k, line = p[over], n[over], k[over], line[over]
            if not len(p):
                break
            d = line[:, None] - p[..., ax]
            low = d > 0
            one = np.where(low.sum(1) == 1, low.argmax(1), (~low).argmax(1))        # the corner that is alone on its side
            i, a, b, c = np.arange(len(p)), one, (one + 1) % 3, (one + 2) % 3
            t = d[i, a] / (d[i, a] - d[i, b])
            u = d[i, a] / (d[i, a] - d[i, c])
            q = []
            for X in (p, n):
                A_, B_, C_ = X[i, a], X[i, b], X[i, c]
                M1, M2 = A_ + (B_ - A_) * t[:, None].astype(X.dtype), A_ + (C_ - A_) * u[:, None].astype(X.dtype)
                q.append(np.concatenate([np.stack([A_, M1, M2], 1), np.stack([M1, B_, C_], 1), np.stack([M1, C_, M2], 1)]))
            p, n, k = q[0], q[1], np.concatenate([k, k, k])
            ok = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1) > 1e-7
            p, n, k = p[ok], n[ok], k[ok]
        p, n, k = (np.concatenate([x[j] for x in done]) for j in range(3))
    return p, n, k


def scatter(job):
    """one block: its models at their places, cut into the cells of the map"""
    block, models = job
    names = list(PALETTE)
    cells, bad, box = {}, 0, A['box']
    for s, _, places in models:
        if SKIP_MODEL.search(s):
            continue
        if box and not any(box[0] - 200 < p[0] + OFFSET[0] < box[2] + 200 and box[1] - 200 < p[1] + OFFSET[1] < box[3] + 200 for p in places):
            continue
        try:
            parts = L.model_parts(f'{A["work"]}/glb/{s}.glb')
        except Exception:
            bad += 1
            continue
        P, N, K = [], [], []
        for name, img, pos, nrm, uv, tris in parts:
            soft = MASKED if MATCH and (name.lower().endswith('_a') and len(name) > 12 or DROP.search(name.lower())) else 0
            if MATCH:
                c = None if HARD.search(name.lower()) else MATCH['use'].get(hashlib.sha1(img).hexdigest() if img else name.lower(), -1)
                c = None if c == -1 else c
            else:
                c = paint(name, img)
            key = hashlib.sha1(img).hexdigest() if img else name.lower()
            if MATCH and c is not None and MATCH.get('twin') is not None:
                soft = 0 if MATCH['table'][c].get('cut') else MASKED if soft or key in MATCH['soft'] else 0
            if c is not None and len(tris):
                P.append(pos[tris])
                N.append(np.concatenate([nrm[tris], np.nan_to_num(uv[tris])], 2))
                twin = MATCH and MATCH.get('twin')
                if MATCH and twin is not None and MATCH['table'][c].get('own'):       # its own picture; panes of a sheet shine
                    pane = sheet(img or MATCH['files'][name.lower()], uv[tris], name, pos[tris], tris) == 125 if str(c) in twin else np.zeros(len(tris), bool)
                    K.append(np.where(pane, twin.get(str(c), c), c).astype(np.uint16))
                else:
                    K.append(sheet(img or MATCH['files'][name.lower()], uv[tris], name, pos[tris], tris) if MATCH and (hashlib.sha1(img).hexdigest() if img else name.lower()) in MATCH['sheets'] else np.full(len(tris), c if MATCH else names.index(c), np.uint16))
                K[-1] = K[-1] + np.uint16(soft)
        if not P:
            continue
        P, N, K = np.concatenate(P), np.concatenate(N), np.concatenate(K)
        for at in places:
            R = turn(at[3:7])
            big = np.array([at[7], at[7], at[8]]) if len(at) > 7 else 1.0        # its size
            p = (P * big) @ R.T + np.array(at[:3]) + OFFSET
            ok = above(p, K % MASKED)
            p, n, k = p[ok], np.concatenate([N[..., :3] @ R.T, N[..., 3:]], 2)[ok], K[ok]
            p, n, k = clip(p, n, k)
            c = np.floor(p.mean(1)[:, :2] / CELL).astype(int)
            for u in np.unique(c, axis=0):
                m = (c == u).all(1)
                cells.setdefault(tuple(u.tolist()), []).append((p[m], n[m].astype('<f4'), k[m]))
    out = []
    for c, v in cells.items():
        f = os.path.join(A['tmp'], 'cells', f'{c[0]}_{c[1]}__{block}.npz')
        np.savez(f, p=np.concatenate([x[0] for x in v]), n=np.concatenate([x[1] for x in v]), k=np.concatenate([x[2] for x in v]))
        out.append(c)
    return block, out, bad


def scatter_solid(f):
    q = np.load(f)
    box, out, d = A['box'], [], os.path.basename(f)[5:-4]
    t, m = q['t'].astype(np.float64) + OFFSET, q['m']
    ok = (m != 125) & above(t)
    t = t[ok]
    c = np.floor(t.mean(1)[:, :2] / CELL).astype(int)
    o = np.lexsort((c[:, 1], c[:, 0]))
    t, c = t[o], c[o]
    cut = np.flatnonzero(np.any(np.diff(c, axis=0), 1)) + 1
    for i, j in zip(np.r_[0, cut], np.r_[cut, len(c)]):
        if j > i:
            np.save(os.path.join(A['tmp'], 'solid', f'{c[i, 0]}_{c[i, 1]}__{d}.npy'), t[i:j].astype('<f8'))
    return d


def bound(T, at):
    """GTA V's collision triangles of one piece, as a composite bound round the piece's middle"""
    V, F = LC.weld([(T.reshape(-1, 3), np.arange(3 * len(T)).reshape(-1, 3))], at)
    if len(F) < 1:
        return None
    o = LC.Out(SHELL)
    kids = struct.unpack_from('<Q', o.d, 0x70)[0] - LC.S
    lo, hi = LC.mesh(o, struct.unpack_from('<Q', o.d, kids)[0] - LC.S, V, F)
    LC.head(o, 0, lo, hi)
    return bytearray(o.d + bytes(-len(o.d) % 16)), len(F)


def finish(raw, B):
    """hangs the bound on a finished model"""
    from formats import resource, split
    S, G = split(raw)
    if B:
        LL.embed(S, B)
    pg = struct.unpack_from('<Q', S, 8)[0] - LL.S0
    S[pg + 8], S[pg + 9] = 1 if len(S) <= 65536 else 2, 1 if len(G) <= 65536 else 2
    return resource(S, G, 0xB, 1)


def grouped(raw, name):
    """the same model as the only one of a drawable dictionary (.zdd): these have a table of their own in the game, with more room"""
    import rhash
    from formats import resource, split
    s, g = split(raw)
    own = [o for o in range(0, len(s) - 7, 8) if LL.S0 <= struct.unpack_from('<Q', s, o)[0] < LL.S0 + len(s)]
    S = bytearray(0x40) + bytes(32) + struct.pack('<I', rhash.joaat(name)) + bytes(12)
    ways = len(S)
    S += bytes(16)
    at = len(S)
    for o in own:
        struct.pack_into('<Q', s, o, struct.unpack_from('<Q', s, o)[0] + at)
    struct.pack_into('<Q', s, 8, 0)                 # only the dictionary has a page map
    struct.pack_into('<Q', S, 8, LL.S0 + 0x40)
    struct.pack_into('<Q', S, 0x18, 1)
    struct.pack_into('<QHHI', S, 0x20, LL.S0 + 0x60, 1, 1, 0)
    struct.pack_into('<QHHI', S, 0x30, LL.S0 + ways, 1, 1, 0)
    struct.pack_into('<Q', S, ways, LL.S0 + at)
    S += s
    S += bytes(-len(S) % 16)
    S[0x48], S[0x49] = 1 if len(S) <= 65536 else 2, 1 if len(g) <= 65536 else 2
    return resource(S, g, 0xB, 1)


def small(p, n, k, most=60.0):
    """halves long edges, each edge alike on both its sides, so that no piece reaches too far"""
    for _ in range(12):
        e = np.stack([np.linalg.norm(p[:, i] - p[:, (i + 1) % 3], axis=1) for i in range(3)], 1)
        bad = e.max(1) > most
        if not bad.any():
            break
        i, a = np.flatnonzero(bad), e[bad].argmax(1)
        b, c = (a + 1) % 3, (a + 2) % 3
        q = []
        for X in (p, n):
            A_, B_, C_ = X[i, a], X[i, b], X[i, c]
            M = (A_ + B_) / 2
            q.append(np.concatenate([X[~bad], np.stack([A_, M, C_], 1), np.stack([M, B_, C_], 1)]))
        p, n, k = q[0], q[1], np.concatenate([k[~bad], k[bad], k[bad]])
    return p, n, k


def dressed(c):
    m = MATCH['table'][c]
    q = bytearray(CONSTS)
    for i, v in [*((int(i), v) for i, v in m['numbers'].items()), *zip((40, 41, 42), m['tint'])]:
        struct.pack_into('<f', q, 4 * i, v)
    if m.get('cut'):                                # the two numbers that every stock cut-out has
        struct.pack_into('<f', q, 4 * 29, 1.0)
        struct.pack_into('<f', q, 4 * 27, .5)
    return dict({n: tuple(m[n]) for n in ('dif', 'spec', 'bump', 'detail')}, consts=bytes(q), cut=bool(m.get('cut')))


def groups(p, n, k, most=None):
    """parts of a cell with few enough materials each; the rarest ones take the look of the nearest one kept"""
    if not MATCH:
        return [(p, n, k)]
    most = most or (15 if MATCH.get('twin') is not None else 3)
    a = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
    w = np.bincount(k, a, len(MATCH['table']))
    order = [int(i) for i in np.argsort(-w) if w[i] > 0]
    if MATCH.get('twin') is not None:               # the skyline: what one donor holds; nearer pieces go through pack()
        most = max(len(d.slots) for d in DONORS) / GROUPS
    keep, tab = order[:int(most * GROUPS + .5)], MATCH['table']
    to = np.arange(len(tab))
    for i in order[int(most * GROUPS + .5):]:
        to[i] = min(keep, key=lambda j: ((np.subtract(tab[i]['mean'], tab[j]['mean']) / 255) ** 2).sum() + (0 if tab[i]['kind'] == tab[j]['kind'] else .1) if 'mean' in tab[i] else ((np.subtract(tab[i]['tint'], tab[j]['tint'])) ** 2).sum() + (0 if tab[i]['base'] == tab[j]['base'] else .3 if tab[i]['kind'] == tab[j]['kind'] else 1))
    k = to[k]
    if MATCH.get('twin') is not None:               # few files (the game has room for 4,100 more): materials used near each other share one
        most_solid, most_cut = max((len(d.slots), len(d.cuts)) for d in DONORS)
        a = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1) + 1e-9
        w = np.bincount(k, a, len(tab))
        mid = np.stack([np.bincount(k, a * p[..., i].mean(1), len(tab)) for i in (0, 1)], 1) / np.maximum(w, 1e-9)[:, None]
        cut = np.array([bool(m.get('cut')) for m in tab])
        todo, out = [np.unique(k)], []
        while todo:
            u = todo.pop()
            if (~cut[u]).sum() > most_solid or cut[u].sum() > most_cut:
                ax = int(np.ptp(mid[u], axis=0).argmax())
                u = u[np.argsort(mid[u, ax], kind='stable')]
                files = max(-(-int((~cut[u]).sum()) // most_solid), -(-int(cut[u].sum()) // most_cut))
                left = files // 2                       # one side fills whole files, so none is left half empty
                fits = (np.cumsum(~cut[u]) <= left * most_solid) & (np.cumsum(cut[u]) <= left * most_cut)
                h = max(1, min(len(u) - 1, int(fits.sum())))
                todo += [u[:h], u[h:]]
            else:
                m = np.isin(k, u)
                out.append((p[m], n[m], k[m]))
        return out
    return [(p[m], n[m], k[m]) for m in (np.isin(k, keep[i:i + GROUPS]) for i in range(0, len(keep), GROUPS))]


TRIS, SOLID_FILE = int(os.environ.get('LS_TRIS', 45000)), 40000                      # most triangles of one file, drawn and solid


def pack(p, n, k, T):
    """a cell as few full files; every material keeps its own look"""
    most_solid, most_cut = max((len(d.slots), len(d.cuts)) for d in DONORS)
    tab, out, todo = MATCH['table'], [], [(p, n, k, T)]
    while todo:
        p, n, k, T = todo.pop()
        if not len(p):
            continue
        q = p.reshape(-1, 3)
        wide = np.ptp(q, axis=0)
        if wide.max() > 2 * REACH:
            ax = int(wide.argmax())
            at = (q[:, ax].min() + q[:, ax].max()) / 2
            a, b = p.mean(1)[:, ax] < at, T.mean(1)[:, ax] < at
            if a.any() and not a.all():
                WHY.append('wide')
                todo += [(p[a], n[a], k[a], T[b]), (p[~a], n[~a], k[~a], T[~b])]
                continue
        units = []
        o = np.argsort(k, kind='stable')
        for u in np.split(o, np.flatnonzero(np.diff(k[o])) + 1):
            c = tab[k[u[0]]].get('cut')
            w = 2 if c and c != 'lift' else 1       # fences are drawn from both sides
            m = -(-len(u) * w // 18000)
            if m > 1:
                u = u[np.argsort(p[u].mean(1)[:, int(wide[:2].argmax())], kind='stable')]
            units += [(len(x) * w, bool(c), x) for x in np.array_split(u, m)]
        solid, m = [T], -(-len(T) // SOLID_FILE)
        while len(solid) < m:                       # the solid triangles, halved where they are most
            solid.sort(key=len)
            x = solid.pop()
            c = x.mean(1)[:, :2]
            o = np.argsort(c[:, int(np.ptp(c, axis=0).argmax())], kind='stable')
            solid += [x[o[:len(o) // 2]], x[o[len(o) // 2:]]]
        cuts = sum(u[1] for u in units)
        files = max(-(-(len(units) - cuts) // most_solid), -(-cuts // most_cut), -(-sum(u[0] for u in units) // (TRIS - 1500)), len(solid))
        F = [[0, 0, 0, []] for _ in range(files)]    # triangles, solid slots, cut slots, units
        for w, c, x in sorted(units, key=lambda u: -u[0]):
            fit = [g for g in F if g[0] + w <= TRIS and g[1 + c] < (most_cut if c else most_solid)]
            if not fit:
                fit = [[0, 0, 0, []]]
                F += fit
            g = min(fit, key=lambda g: g[0])
            g[0] += w
            g[1 + c] += 1
            g[3].append(x)
        F = [g for g in F if g[3]]
        for i, g in enumerate(F):
            x = np.concatenate(g[3])
            out.append((p[x], n[x], k[x], np.concatenate(solid[i:]) if i == len(F) - 1 and i < len(solid) else solid[i] if i < len(solid) else T[:0]))
    return out


WHY = []                                            # why the last pieces were cut in two
REACH = 127.05                                      # a point may lie 128 m from its model's middle


def piece(name, p, n, k, T):
    names = list(PALETTE)
    lo, hi = p.reshape(-1, 3).min(0), p.reshape(-1, 3).max(0)
    if (hi - lo).max() > 2 * REACH:
        WHY.append('wide')
        return None
    at = np.round((lo + hi) / 2)
    if len(T):                                      # the middle of what is seen and what is solid, if all of it stays in reach
        l, h = np.minimum(lo, T.reshape(-1, 3).min(0)), np.maximum(hi, T.reshape(-1, 3).max(0))
        both = np.round((l + h) / 2)
        if max((both - lo).max(), (hi - both).max()) < 127.6:
            at = both
    meshes, size = [], 0
    cut = sum(bool(MATCH['table'][c].get('cut')) for c in np.unique(k)) if MATCH else 0
    need = len(np.unique(k)) - cut
    if not any(len(d.slots) >= need and len(d.cuts) >= cut for d in DONORS):
        WHY.append('materials')
        return None
    for c in np.unique(k):
        q, m = p[k == c], n[k == c]
        look = MATCH['table'][c] if MATCH else {}
        if look.get('cut') == 'lift':                   # paint lies a finger above its road
            q = q + m[..., :3] * .012
        elif look.get('raise'):
            q = q + m[..., :3] * look['raise']
        elif look.get('cut'):                           # a fence is seen from both sides
            q, m = np.concatenate([q, q]), np.concatenate([m, m * np.array([-1, -1, -1, 1, 1])[:m.shape[2]]])
        face = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
        ax = np.abs(face).argmax(1)
        u = np.where((ax == 0)[:, None], q[..., 1], q[..., 0])
        v = np.where((ax == 2)[:, None], q[..., 1], -q[..., 2])
        uv = np.stack([u, v], -1).reshape(-1, 2) / (MATCH['table'][c]['metres'] if MATCH else METRES)
        if MATCH and MATCH['table'][c].get('own'):
            own = m[..., 3:]                        # a picture repeated beyond reason on one triangle is laid out by metres
            wild = np.ptp(own, axis=1).max(1) > np.maximum(24, 3 * np.ptp(q, axis=1).max(1))
            uv = np.where(wild[:, None, None], uv.reshape(-1, 3, 2), own).reshape(-1, 2)
        a = L.fit_uvs((q - at).reshape(-1, 3), m[..., :3].reshape(-1, 3), uv, np.arange(3 * len(q)).reshape(-1, 3))
        if len(a[3]):
            meshes.append((dressed(c) if MATCH else STOCK[names[c]], a))
            size += 20 * len(a[0]) + 6 * len(a[3])
    if not meshes:
        return []
    if size > (3.4e6 if MATCH and MATCH.get('twin') is not None else BYTES) and len(p) > 400 or any(len(a[0]) > 65000 for _, a in meshes):
        WHY.append('size')
        return None
    meshes.sort(key=lambda x: -len(x[1][3]))
    cut = sum(isinstance(t, dict) and t.get('cut', False) for t, _ in meshes)
    donor = min((d for d in DONORS if len(d.slots) >= len(meshes) - cut and len(d.cuts) >= cut), key=lambda d: (d.geometries, len(d.data)))
    M = [(t, L.NMesh(*a)) for t, a in meshes]
    try:
        raw = L.build(donor, M, dict(consts=CONSTS), DW, ZDR)
    except SystemExit as e:                         # more than one list of corners can hold
        if len(p) < 400 or 'too big' not in str(e):
            raise
        WHY.append('index')
        return None
    B = bound(T, at) if len(T) else None
    data = finish(raw, B and B[0])
    alone = B or not A.get('grouped')
    if not alone:
        data = grouped(data, name)
    with open(os.path.join(A['out'], 'stream', name + ('.zdr' if alone else '.zdd')), 'wb') as f:
        f.write(data)
    P = np.concatenate([m.p for _, m in M])
    lo, hi = P.min(0), P.max(0)
    if B:                                           # the box of the type holds the collision too
        t = T.reshape(-1, 3) - at
        lo, hi = np.minimum(lo, t.min(0)), np.maximum(hi, t.max(0))
    return [(name, at.tolist(), lo.tolist(), hi.tolist(), sum(len(m.tris) for _, m in M), B[1] if B else 0, len(data))]


MASKED = 30000                                      # added to the material of parts whose mask of soft edges is lost


def opened(p, n, k):
    """cuts the doorways of rooms (--open) out of walls that close them; everything beside the hole stays"""
    for o in A.get('openings') or []:
        mid, a, f = (np.array(o[c]) for c in ('mid', 'along', 'through'))
        half = np.array([o['width'] / 2, o['depth'], o['height'] / 2])
        F = np.stack([a, f, [0, 0, 1.0]])
        u = (p - mid) @ F.T
        m = np.cross(u[:, 1] - u[:, 0], u[:, 2] - u[:, 0])
        hit = (u.min(1) < half).all(1) & (u.max(1) > -half).all(1) & (np.abs(m[:, 1]) > .7 * np.linalg.norm(m, axis=1))
        if not hit.any():
            continue
        P, N, K = [p[~hit]], [n[~hit]] if n is not None else None, [k[~hit]] if k is not None else None
        for i in np.flatnonzero(hit):
            left, out = [np.eye(3)], []                      # corners as shares of the triangle's own
            for ax, s in ((0, 1), (0, -1), (2, 1), (2, -1)):
                rest = []
                for g in left:
                    d = s * (g @ u[i])[:, ax] - half[ax]
                    I, J = [], []
                    for x in range(len(g)):
                        y = (x + 1) % len(g)
                        (J if d[x] > 0 else I).append(g[x])
                        if (d[x] > 0) != (d[y] > 0):
                            c = g[x] + (g[y] - g[x]) * d[x] / (d[x] - d[y])
                            I.append(c)
                            J.append(c)
                    if len(J) > 2:
                        out.append(np.array(J))
                    if len(I) > 2:
                        rest.append(np.array(I))
                left = rest
            if any((np.abs((g @ u[i])[:, 1]) > half[1]).all() for g in left):
                out = [np.eye(3)]                            # it passes before or behind the doorway
            q = [g[[0, x, x + 1]] for g in out for x in range(1, len(g) - 1)]
            q = [g for g in q if np.linalg.norm(np.cross(*((g @ p[i])[1:] - (g @ p[i])[0]))) > 1e-5]
            if q:
                P.append(np.array([g @ p[i] for g in q]).astype(p.dtype))
                if n is not None:
                    N.append(np.array([g @ n[i] for g in q]).astype(n.dtype))
                    K.append(np.full(len(q), k[i], k.dtype))
        p = np.concatenate(P)
        if n is not None:
            n, k = np.concatenate(N), np.concatenate(K)
    return p, n, k


def paved(p, k):
    """dark glass lying on the ground is pavement: windows never face up at street level"""
    if not MATCH or MATCH.get('rooms') or not len(p):
        return k
    T = MATCH['table']
    glass = np.array([m['kind'] == 'glass' for m in T])
    road = next(i for i, m in enumerate(T) if m['kind'] == 'asphalt' and not m['ground'])
    glass &= ~np.array([bool(m.get('own')) for m in T])       # a picture of its own already is pavement
    b = k % MASKED
    f = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    c = p.mean(1)
    on = glass[np.minimum(b, len(T) - 1)] & (b < len(T)) & (np.abs(f[:, 2]) > .9 * np.linalg.norm(f, axis=1)) & (np.abs(c[:, 2] - height(c)) < 1.0)
    return np.where(on, k - b + road, k).astype(k.dtype)


def bare(p, n, k, near=.15, size=4.0):
    """covered(), but a large triangle goes only if it lies on another surface everywhere, not just in its middle"""
    top = k >= MASKED
    if not top.any() or top.all():
        return p, n, k % MASKED
    low, q = np.flatnonzero(top), p[~top]
    t = p[low]
    gone = covered(t.mean(1), t, q, near, size)
    a = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) / 2
    for w in ((.9, .05, .05), (.05, .9, .05), (.05, .05, .9), (.48, .48, .04), (.04, .48, .48), (.48, .04, .48)):
        i = np.flatnonzero(gone & (a > .5))
        if not len(i):
            break
        gone[i] = covered((t[i] * np.array(w)[None, :, None]).sum(1), t[i], q, near, size)
    keep = np.ones(len(p), bool)
    keep[low[gone]] = False
    return p[keep], n[keep], (k % MASKED)[keep]


def covered(mid, t, q, near, size):
    """takes away masked triangles that lie flat on another surface: without their mask they are hard patches"""
    up = {}
    e1, e2 = q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]
    nq = np.cross(e1, e2)
    nq /= np.maximum(np.linalg.norm(nq, axis=1, keepdims=True), 1e-9)
    a, b = np.floor((q.min(1) - near) / size).astype(int), np.floor((q.max(1) + near) / size).astype(int)
    box = np.floor(mid / size).astype(int)
    for i, c in enumerate(map(tuple, box.tolist())):
        up.setdefault(c, []).append(i)
    f = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    f /= np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-9)
    gone = np.zeros(len(t), bool)
    base = np.minimum(a.min(0), box.min(0))
    dim = np.maximum(b.max(0), box.max(0)) - base + 1
    key = lambda c: ((c[..., 0] - base[0]) * dim[1] + c[..., 1] - base[1]) * dim[2] + c[..., 2] - base[2]
    want = np.unique(key(box))
    span = b - a + 1
    ids, ks = [], []
    for sp in np.unique(span, axis=0):                  # every surface goes into all the boxes it touches
        w = np.flatnonzero((span == sp).all(1))
        off = np.stack(np.meshgrid(*[np.arange(v) for v in sp], indexing='ij'), -1).reshape(-1, 3)
        for o in np.array_split(off, max(1, len(off) * len(w) // 4000000 + 1)):
            kk = key(a[w][:, None] + o[None]).ravel()
            m = np.isin(kk, want)
            ids.append(np.repeat(w, len(o))[m])
            ks.append(kk[m])
    ids, ks = np.concatenate(ids), np.concatenate(ks)
    order = np.argsort(ks, kind='stable')
    ids, ks = ids[order], ks[order]
    for c, who in up.items():
        kc = key(np.array(c))
        j = ids[np.searchsorted(ks, kc):np.searchsorted(ks, kc, 'right')]
        if not len(j):
            continue
        for w in np.array_split(np.array(who), max(1, len(who) * len(j) // 2000000 + 1)):
            r = mid[w][:, None] - q[j, 0][None]
            ok = (np.abs(f[w] @ nq[j].T) > .9) & (np.abs((r * nq[j]).sum(2)) < near)
            u, v = e1[j], e2[j]
            uu, uv, vv = (u * u).sum(1), (u * v).sum(1), (v * v).sum(1)
            ru, rv = (r * u).sum(2), (r * v).sum(2)
            d = np.maximum(uu * vv - uv * uv, 1e-12)
            g, h = (vv * ru - uv * rv) / d, (uu * rv - uv * ru) / d
            gone[w] = (ok & (g > -.01) & (h > -.01) & (g + h < 1.01)).any(1)
    return gone


FARVIEW = re.compile(r'superlod|slod|_lod(_|$)|lod_ctyhll|[a-z]_lod[a-z]')


def shells(p, n, k, near=.35):
    """takes away far-view triangles where the real surface stands; where nothing else stands they stay"""
    if not MATCH or MATCH.get('twin') is None:
        return p, n, k
    ids = {i for m, i in MATCH['use'].items() if i >= 0 and FARVIEW.search(m)}
    ids |= {MATCH['twin'][str(i)] for i in ids if str(i) in MATCH['twin']}
    far = np.isin(k % MASKED, list(ids))
    if not far.any() or far.all():
        return p, n, k
    whole = ~np.array([bool(m.get('cut')) for m in MATCH['table']])
    real = np.flatnonzero(~far & (k < MASKED) & whole[k % MASKED])
    q = p[real].astype(float)
    e1, e2 = q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]
    m = np.cross(e1, e2)
    size = np.linalg.norm(m, axis=1)
    ok = size > 1e-6
    q, e1, e2, m = q[ok], e1[ok], e2[ok], m[ok] / size[ok][:, None]
    lo, hi = q.min(1) - near, q.max(1) + near
    keep = np.ones(len(p), bool)
    todo = np.flatnonzero(far)
    base = np.floor(p.reshape(-1, 3).min(0) / 8).astype(int) - 1
    box = lambda v: np.floor(v / 8).astype(int) - base
    want = {}                                           # boxes of 8 m: which shell triangles touch them
    A_, B_ = box(p[todo].min(1)), box(p[todo].max(1))
    for i, a, b in zip(todo.tolist(), A_.tolist(), B_.tolist()):
        want[i] = [(x, y, z) for x in range(a[0], b[0] + 1) for y in range(a[1], b[1] + 1) for z in range(a[2], b[2] + 1)]
    dim = box(p.reshape(-1, 3).max(0)) + 3
    used = np.zeros(dim, bool)
    for a, b in zip(A_, B_):
        used[a[0]:b[0] + 1, a[1]:b[1] + 1, a[2]:b[2] + 1] = True
    hold = {}
    C_, D_ = np.maximum(box(lo), 0), np.minimum(box(hi), dim - 1)
    for j, (a, b) in enumerate(zip(C_.tolist(), D_.tolist())):
        if used[a[0]:b[0] + 1, a[1]:b[1] + 1, a[2]:b[2] + 1].any():
            for x in range(a[0], b[0] + 1):
                for y in range(a[1], b[1] + 1):
                    for z in range(a[2], b[2] + 1):
                        if used[x, y, z]:
                            hold.setdefault((x, y, z), []).append(j)
    hold = {b: np.array(v) for b, v in hold.items()}
    for i in todo:
        t = p[i].astype(float)
        f = np.cross(t[1] - t[0], t[2] - t[0])
        a = np.linalg.norm(f)
        if a < 1e-6:
            continue
        c = [hold[b] for b in want[i] if b in hold]
        if not c:
            continue
        c = np.unique(np.concatenate(c)) if len(c) > 1 else c[0]
        c = c[(lo[c] < t.max(0)).all(1) & (hi[c] > t.min(0)).all(1)]
        c = c[m[c] @ (f / a) > .9]
        if not len(c):
            continue
        g = int(np.clip(np.sqrt(a / 2) * 2, 4, 14))     # a point about every half metre
        w = np.array([[u + .1, v + .1, g + .1 - u - v] for u in range(g + 1) for v in range(g + 1 - u)])
        x = (w / w.sum(1, keepdims=True)) @ t
        r = x[:, None] - q[c, 0][None]
        ru, rv = (r * e1[c]).sum(2), (r * e2[c]).sum(2)
        uu, uv, vv = (e1[c] ** 2).sum(1), (e1[c] * e2[c]).sum(1), (e2[c] ** 2).sum(1)
        d = np.maximum(uu * vv - uv * uv, 1e-12)
        s, u = (vv * ru - uv * rv) / d, (uu * rv - uv * ru) / d
        keep[i] = not ((np.abs((r * m[c]).sum(2)) < near) & (s > -.02) & (u > -.02) & (s + u < 1.02)).any(1).all()
    return p[keep], n[keep], k[keep]


def write(cell):
    x, y = cell
    try:
        S = [np.load(f) for f in glob.glob(os.path.join(A['tmp'], 'cells', f'{x}_{y}__*.npz'))]
        p, n, k = (np.concatenate([s[c] for s in S]) for c in 'pnk')
        p, n, k = opened(p, n, k)
        k = paved(p, k)
        p, n, k = bare(*shells(p, n, k))
        H = [np.load(f) for f in glob.glob(os.path.join(A['tmp'], 'solid', f'{x}_{y}__*.npy'))]
        T = np.concatenate(H) if H else np.zeros((0, 3, 3))
        T = opened(T, None, None)[0]
        out, todo = [], []
        WHY.clear()
        if MATCH and MATCH.get('twin') is not None:
            todo = pack(*small(p, n, k), T)
        else:
            for g in groups(*small(p, n, k)):           # the first one carries the collision
                todo.append((*g, T if not todo else T[:0]))
        first = len(todo)
        while todo:
            p, n, k, T = todo.pop()
            if not len(p):
                continue
            got, tried = None, False
            if len(p) <= (TRIS if MATCH and MATCH.get('twin') is not None else MOST) and len(T) <= SOLID_MOST:
                tried = True
                got = piece(f'{A["near"]}_{x:02d}_{-y:02d}_{len(out):02d}'.replace('-', 'm'), p, n, k, T)
            if got is None:
                if not tried:
                    WHY.append('triangles' if len(T) <= SOLID_MOST else 'solid')
                c = p.mean(1)
                wide = np.ptp(p.reshape(-1, 3), axis=0)
                ax = int(wide.argmax()) if wide.max() > 2 * REACH else int(wide[:2].argmax())
                mid = (c[:, ax].min() + c[:, ax].max()) / 2 if wide.max() > 2 * REACH else np.median(c[:, ax])
                a, b = c[:, ax] < mid, T.mean(1)[:, ax] < mid
                if len(p) == 1:                     # nothing left to halve
                    print('left out one triangle of', cell, flush=True)
                    continue
                if a.all() or not a.any():
                    a = np.arange(len(p)) < len(p) // 2
                todo += [(p[a], n[a], k[a], T[b]), (p[~a], n[~a], k[~a], T[~b])]
            else:
                out += got
        with open(os.path.join(A['tmp'], f'why_{x}_{y}.json'), 'w') as f:
            json.dump(dict(cell=cell, first=first, pieces=len(out), tris=sum(o[4] for o in out), solid=sum(o[5] for o in out), mb=sum(o[6] for o in out) / 1e6, why={w: WHY.count(w) for w in set(WHY)}), f)
        return cell, out, ''
    except BaseException as e:
        import traceback
        return cell, [], traceback.format_exc()[-500:]


def skyline(c):
    """the biggest faces of a cell, drawn from far away"""
    x, y = c
    try:
        S = [np.load(f) for f in glob.glob(os.path.join(A['tmp'], 'cells', f'{x}_{y}__*.npz'))]
        p, n, k = (np.concatenate([s[c] for s in S]) for c in 'pnk')
        p, n, k = opened(p, n, k)
        k = paved(p, k)
        p, n, k = bare(*shells(p, n, k))
        a = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1) / 2
        if MATCH and MATCH.get('twin') is not None:
            a = a * ~np.array([bool(m.get('cut')) for m in MATCH['table']])[k]
        up = p[..., 2].max(1) - height(p.mean(1)[:, None])[:, 0]
        tall = np.where(up > 25.0, FAR_AREA, up > 5.0)      # towers are often made of narrow strips: up there 1 m2 is enough
        out, most = [], FAR_MOST
        own = MATCH and MATCH.get('twin') is not None
        if own:                                     # whole buildings down to the street, every face with its own picture
            big = np.flatnonzero((a > FAR_OWN) & (up > .5))
        else:
            big = np.argsort(-a * tall)[:most]
            big = big[(a * tall)[big] > FAR_AREA]
        if len(big) < 30:
            return c, [], ''
        if own:
            todo = [t[:3] for t in pack(*small(p[big], n[big], k[big]), np.zeros((0, 3, 3)))]
        else:
            todo = groups(*small(p[big], n[big], k[big]), most=2)
        while todo:
            p, n, k = todo.pop()
            if not len(p):
                continue
            got = piece(f'{A["skyline"]}_{x:02d}_{-y:02d}_{len(out)}'.replace('-', 'm'), p, n, k, np.zeros((0, 3, 3)))
            if got is None:
                q, wide = p.mean(1), np.ptp(p.reshape(-1, 3), axis=0)
                ax = int(wide.argmax())
                b = q[:, ax] < (q[:, ax].min() + q[:, ax].max()) / 2
                if len(p) == 1:
                    continue
                if b.all() or not b.any():
                    b = np.arange(len(p)) < len(p) // 2
                todo += [(p[b], n[b], k[b]), (p[~b], n[~b], k[~b])]
            else:
                out += got
        return c, out, ''
    except BaseException:
        import traceback
        return c, [], traceback.format_exc()[-500:]


def main():
    ap = argparse.ArgumentParser()
    for a in ('work', 'land', 'tris', 'stock', 'donor-dir', 'donor-typ', 'vise-scripts', 'atlas', 'mould', 'out', 'tmp', 'landtmp'):
        ap.add_argument('--' + a, required=True)
    ap.add_argument('--box', type=float, nargs=4)
    ap.add_argument('--offset', type=float, nargs=3, default=[-10850.0, 9090.0, 0.0])
    ap.add_argument('--most', type=int, default=20000)
    ap.add_argument('--solid-most', type=int, default=40000)
    ap.add_argument('--match')
    ap.add_argument('--open')
    ap.add_argument('--near', default='lsb')
    ap.add_argument('--skyline', default='lsf')
    ap.add_argument('--types', default='ls_build.ztyp')
    ap.add_argument('--list', default='10_ls_buildings.json')
    ap.add_argument('--jobs', type=int, default=8)
    ap.add_argument('--grouped', action='store_true')      # pieces without collision become dictionaries of one model
    ap.add_argument('--step', choices=('all', 'scatter', 'write'), default='all')      # scatter: only cut into cells; write: from the cells of an earlier run
    ap.add_argument('--stream', type=float, default=420.0)
    ap.add_argument('--far', type=float, default=1800.0)
    a = vars(ap.parse_args())
    a['openings'] = json.load(open(a['open'])) if a['open'] else []
    t0 = time.time()
    say = lambda *x: print(f'[{time.time() - t0:5.0f}s]', *x, flush=True)
    for d in ('cells', 'solid') if a['step'] != 'write' else ():                    # our own scratch
        shutil.rmtree(os.path.join(a['tmp'], d), ignore_errors=True)
        os.makedirs(os.path.join(a['tmp'], d))
    os.makedirs(os.path.join(a['out'], 'stream'), exist_ok=True)
    jobs = []
    for f in sorted(glob.glob(a['work'] + '/blocks_*.json')):
        jobs += [(f'{os.path.basename(f)[7:-5]}.{b}', m) for b, m in json.load(open(f)).items()]
    jobs.sort(key=lambda j: -len(j[1]))
    cells, bad = set(), 0
    if a['step'] == 'write':
        cells = {tuple(map(int, os.path.basename(f).split('__')[0].split('_'))) for f in glob.glob(os.path.join(a['tmp'], 'cells', '*.npz'))}
    else:
        with ProcessPoolExecutor(a['jobs'], initializer=start, initargs=(a,)) as ex:
            solid = [ex.submit(scatter_solid, f) for f in glob.glob(a['tris'] + '/tris_*.npz')]
            for _, c, n in ex.map(scatter, jobs):
                cells.update(c)
                bad += n
            [s.result() for s in solid]
    b = a['box']
    cells = sorted(c for c in cells if not b or c[0] * CELL < b[2] and (c[0] + 1) * CELL > b[0] and c[1] * CELL < b[3] and (c[1] + 1) * CELL > b[1])
    say(f'{len(cells)} cells, {bad} models unreadable')
    if a['step'] == 'scatter':
        return
    made, wrong = [], []
    with ProcessPoolExecutor(a['jobs'], initializer=start_write, initargs=(a,)) as ex:
        for c, m, e in ex.map(write, cells):
            made += m
            if e:
                wrong.append((c, e))
        near_ones = len(made)
        for c, m, e in ex.map(skyline, cells):
            made += m
            if e:
                wrong.append((c, e))
    for c, e in wrong[:3]:
        print(c, e)
    sys.path.insert(0, os.path.join(a['vise_scripts'], 'stream-prop'))
    import convert_ls_rage9 as C
    import map_types
    import rhash
    with open(os.path.join(a['out'], 'stream', a['types']), 'wb') as f:
        f.write(C.archetypes(map_types, open(a['donor_typ'], 'rb').read(), 'prop_am_camera_action_01a', [(m[0], m[2], m[3]) for m in made], 6000.0, dicts={m[0] for m in made if not m[5]} if a['grouped'] else ()))
    with open(os.path.join(a['out'], a['list']), 'w') as f:
        json.dump({'format': 'gta6-ocean-bridge-addon-v1', 'props': [
            dict(name=m[0], visual_hash64=f'0x{rhash.mm3_64(m[0]):016X}', collision_hash64='0x0000000000000000', x=m[1][0], y=m[1][1], z=m[1][2],
                 stream=a['stream'] if m[0].startswith(a['near'] + '_') else a['far'], solid=int(m[5] > 0), rx=0.0, ry=0.0, rz=0.0) for m in made]}, f, indent=1)
    X = np.array([m[1][:2] for m in made[:near_ones]])
    near = [int((np.hypot(*(X - x).T) < a['stream']).sum()) for x in X]
    say(f'{near_ones} near and {len(made) - near_ones} skyline pieces, {len(wrong)} cells failed, {sum(m[4] for m in made)} triangles drawn, {sum(m[5] for m in made)} solid, {sum(m[6] for m in made) / 1e6:.0f} MB, largest {max(m[6] for m in made)}; at most {max(near)} near pieces within {a["stream"]:.0f} m')
    F = np.array([m[1][:2] for m in made[near_ones:]] or [[0, 0]])
    for r0, r1 in ((250, 1500), (300, 1500), (350, 1800), (420, 1800)):
        tot = [int((np.hypot(*(X - x).T) < r0).sum() + (np.hypot(*(F - x).T) < r1).sum()) for x in X[::5]]
        print(f'   near {r0} m + skyline {r1} m: at most {max(tot)}, usually {int(np.median(tot))}')


if __name__ == '__main__':
    main()

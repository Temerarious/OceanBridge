"""Los Santos' own pictures for GTA VI: step 1 collects and packs them, step 2 writes the pack and the table of materials.

ls_own.py collect <work> <match.json> <folder> <VISE scripts> <stock pack>     (from the reader's own GTA V export)
ls_own.py table <folder> <stock pack> <VISE scripts> <out pack> <leonida materials.json> <match in> <match out> [<match in> <match out> ...]"""
import glob
import hashlib
import io
import hashlib
import json
import os
import re
import struct
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
FLAT, GLASSY = 147, 'glass'

# Preserve native 1024px resolution for roads (painted street markings), mud/ground, and signage.
HIGH_DETAIL_RE = re.compile(
    r'road|asphalt|tarmac|highway|street|marking|crosswalk|curb|kerb|'
    r'mud|dirt|earth|soil|gravel|sand|grass|terrain|ground|'
    r'sign|billboard|logo|store|shop|bank|poster|banner',
    re.IGNORECASE,
)

# Material kinds that retain their matched newer-title normal (bump) and micro-detail
# maps underneath the original diffuse texture (keeping markings & signage intact).
KEEP_BUMP_KINDS = {
    'road', 'asphalt', 'tarmac', 'mud', 'dirt', 'earth', 'soil', 'sand',
    'gravel', 'grass', 'rock', 'concrete', 'brick', 'stone', 'blocks',
    'slabs', 'wood', 'planks', 'plaster', 'oldplaster', 'siding',
    'shutter', 'ribbed', 'roof', 'tile', 'tiles', 'metal',
}


def start(work, folder, vise, pack, need, cuts):
    global WORK, OUT, NEED, TT, TP, Q, CUTS
    CUTS = cuts
    import ls_pool as Q
    WORK, OUT, NEED = work, folder, need
    TT = Q.tools(vise)
    TP = Q.templates(TT, TT.read_pool_directory(pack))


def side(v, top):
    return int(min(top, max(64, 2 ** round(np.log2(max(v, 1))))))


def cutout(im, tpl):
    """a picture with holes; the smaller sizes keep the same share of solid points, so wires do not vanish with distance"""
    from PIL import Image
    _, _, lay, mips = tpl
    levels = TT._mip_chain(im, mips)
    share = (np.asarray(im.getchannel('A')) > 110).mean()
    for i, l in enumerate(levels):
        a = np.asarray(l.getchannel('A'), float)
        at = np.quantile(a, 1 - share) if 0 < share < 1 else 128
        a = a * 128 / np.clip(at, 40, 255) if i else a * 128 / 110
        levels[i] = Image.merge('RGBA', (*l.split()[:3], Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))))
    return Q.tiled(lay, [TT._compress_bc(l, 'BC3') for l in levels])


def convert(k, src, top=512):
    """one picture -> <key>.bin (ready for the pack) with its shape in the name"""
    from PIL import Image
    if isinstance(src, str) and HIGH_DETAIL_RE.search(f'{k} {os.path.basename(src)}'):
        top = max(top, 1024)
    elif HIGH_DETAIL_RE.search(str(k)):
        top = max(top, 1024)
    im = Image.open(src).convert('RGBA')
    w, h = side(im.width, top), side(im.height, top)
    cut = k in CUTS
    form = 78 if cut else 72
    if cut and im.getchannel('A').getextrema()[0] > 100:
        raise ValueError('no holes in this picture')
    while (form, w, h) not in TP:                      # stock has no picture of this shape: the next one that exists
        w, h = (w, h * 2) if h < w else (w * 2, h)
        if max(w, h) > 1024:
            w = h = top
    if im.getchannel('A').getextrema()[0] < 255:
        im = TT._bleed_rgb(im.resize((w, h), Image.LANCZOS))
    if cut:
        data = cutout(im.resize((w, h), Image.LANCZOS) if im.size != (w, h) else im, TP[78, w, h])
    else:
        data = Q.encode(TT, im.convert('RGB'), TP[72, w, h])
    small = np.asarray(im.convert('RGB').resize((16, 16), Image.BOX), float).reshape(-1, 3).mean(0)
    f = f'{OUT}/{"a_" if cut else ""}{k}.{w}.{h}.' + '.'.join(str(int(c)) for c in small) + '.bin'
    open(f + str(os.getpid()), 'wb').write(data)
    os.replace(f + str(os.getpid()), f)


def shared(j):
    k, f = j
    try:
        convert(k, f)
        return ''
    except Exception as e:
        return f'{k}: {e}'


def inside(s):
    """pictures that are stored in a model itself"""
    import ls_rage9 as L
    bad = ''
    try:
        for name, img, *_ in L.model_parts(f'{WORK}/glb/{s}.glb'):
            k = img and hashlib.sha1(img).hexdigest()
            if k and k in NEED and not glob.glob(f'{OUT}/{"a_" if k in CUTS else ""}{k}.*.bin'):
                convert(k, io.BytesIO(img))
    except Exception as e:
        bad = f'{s}: {e}'
    return bad


def collect(work, match, folder, vise, pack, classes):
    import ls_buildings as B
    import ls_match as M
    t0 = time.time()
    os.makedirs(folder, exist_ok=True)
    have = {os.path.basename(f).split('.')[0] for f in glob.glob(folder + '/*.bin')}
    m = json.load(open(match))['use']
    cuts = {k for k, v in json.load(open(classes)).items() if v in ('cut', 'lift') and k in m}
    use = {k for k, i in m.items() if i != -1 and k not in cuts and k not in have} | {k for k in cuts if 'a_' + k not in have}
    M.init(work)
    files, need, none = [], set(), []
    for k in use:
        if len(k) == 40 and all(c in '0123456789abcdef' for c in k):
            need.add(k)
        else:
            f = M.shared_file(k)
            files.append((k, f)) if f else none.append(k)
    models = set()
    for f in glob.glob(work + '/blocks_*.json'):
        for ms in json.load(open(f)).values():
            models.update(s for s, *_ in ms if not B.SKIP_MODEL.search(s))
    with ProcessPoolExecutor(10, initializer=start, initargs=(work, folder, vise, pack, need, cuts)) as ex:
        bad = [b for b in ex.map(shared, files, chunksize=16) if b]
        if need:
            bad += [b for b in ex.map(inside, sorted(models), chunksize=16) if b]
    made = glob.glob(folder + '/*.bin')
    print(len(made), 'pictures', round(sum(os.path.getsize(f) for f in made) / 1e6), 'MB;', len(none), 'without a picture;', len(bad), 'failed', bad[:3], round(time.time() - t0), 's')


PACKS = 4                                           # ttdb_props_<n>_3: the lowest two bits of a key name the pack


def one_pack(j):
    n, pack, out, vise, items = j
    import ls_pool as Q
    tt = Q.tools(vise)
    items = [(k, r, p, open(f, 'rb').read()) for k, r, p, f in items]
    size = Q.write(tt, pack, out, items)
    P = tt.read_pool_directory(out)
    return f'pack {n}: {size / 1e6:.0f} MB, {P["count"]} pictures; {Q.check(tt, pack, out, items)}'


def table(folder, pack, vise, out, leo, classes, pairs):
    import ls_pool as Q
    t0 = time.time()
    tt = Q.tools(vise)
    P = tt.read_pool_directory(pack)
    tp = Q.templates(tt, P)
    mats = json.load(open(leo))
    flat, own, items, kinds = mats[FLAT], {}, [], json.load(open(classes))
    stock = [pack.replace('props_0_3', f'props_{i}_3') for i in range(PACKS)]
    last = [tt.read_pool_directory(s)['keys'][-1] for s in stock]
    assert all(v & 3 == i for i, v in enumerate(last))
    items = [[] for _ in range(PACKS)]
    frozen = json.load(open(os.environ['LS_KEYS'])) if os.environ.get('LS_KEYS') else {}      # keys that finished models already use (ls_own_keys.py)
    taken = {v for p in frozen.values() for v in p}
    ms = [json.load(open(a)) for a, _ in pairs]
    cuts = {k for k, v in kinds.items() if v in ('cut', 'lift')}
    wanted = {'a_' + k if k in cuts else k for m in ms for k, i in m['use'].items() if i != -1 or k in cuts} | set(frozen)
    for f in sorted(glob.glob(folder + '/*.bin')):
        k, w, h, *c = os.path.basename(f)[:-4].split('.')
        if k not in wanted or k in own:
            continue
        rec, pieces, *_ = tp[78 if k.startswith('a_') else 72, int(w), int(h)]
        i = len(own) % PACKS
        if k in frozen:
            own[k] = dict(dif=frozen[k], mean=[int(v) for v in c])
            items[frozen[k][0] & 3].append((frozen[k][0], rec, pieces, f))
            continue
        # The game files loaded pictures by the low digits of their key: keys must be spread like its own, not counted up.
        for salt in range(100):
            h = hashlib.blake2b(f'{k}/{salt}'.encode(), digest_size=16).digest()
            key = last[i] + 4 + int.from_bytes(h[:8], 'little') % (2 ** 64 - 1024 - last[i])
            key = (key & ~3) | i
            name = int.from_bytes(h[8:12], 'little')
            if key > last[i] and key not in taken and name not in taken and name > 0xFFFF:
                break
        else:
            raise SystemExit('no free key')
        taken |= {key, name}
        own[k] = dict(dif=[key, name], mean=[int(v) for v in c])
        items[i].append((key, rec, pieces, f))
    for m, (_, dest) in zip(ms, pairs):
        glass = next(t for t in m['table'] if t['kind'] == GLASSY)
        sheets, twin = set(m['sheets']), {}
        for t in m['table']:
            t['mean'] = [255 * min(1, v) ** .45 for v in t['tint']]
        tab, use = m['table'], m['use']
        for k, i in use.items():
            see = kinds.get(k) if k in cuts and 'a_' + k in own else None
            if see:                                     # a cut-out: also those left out until now
                use[k] = len(tab)
                tab.append(dict(tab[0], **own['a_' + k], kind='fence' if see == 'cut' else 'paint', tint=[1.0, 1.0, 1.0], bump=flat['bump'], own=True, cut=see))
                continue
            if i == -1 or k not in own:
                continue
            old = tab[i]
            keep_bump = old.get('kind', '').lower() in KEEP_BUMP_KINDS or kinds.get(k) == 'track'
            base = dict(
                old,
                **own[k],
                tint=[1.0, 1.0, 1.0],
                bump=old['bump'] if (keep_bump and old.get('bump')) else flat['bump'],
                own=True,
            )
            if old['kind'] == GLASSY and k not in sheets:
                base.update(spec=glass['spec'], bump=glass['bump'], detail=glass['detail'])
            elif old['kind'] == GLASSY:
                base.update(kind='plaster', spec=tab[0]['spec'], detail=tab[0]['detail'], numbers=tab[0]['numbers'])
            if kinds.get(k) == 'track':                 # dirt roads and verges that lie on the ground
                base['raise'] = .03
            use[k] = len(tab)
            tab.append(base)
            if k in sheets:
                twin[use[k]] = len(tab)
                tab.append(dict(base, kind='glass', spec=glass['spec'], detail=glass['detail'], numbers=glass['numbers']))
        m['twin'], m['soft'] = twin, [k for k, v in kinds.items() if v == 'soft']
        json.dump(m, open(dest, 'w'))
        print(dest, len(tab), 'materials,', sum(i != -1 and tab[i].get('own', False) for i in use.values()), 'of', sum(i != -1 for i in use.values()), 'pictures are our own')
    assert not set(frozen) - set(own), 'pictures of finished models are missing'
    for l in items:
        l.sort(key=lambda v: v[0])
    jobs = [(i, stock[i], out.replace('props_0_3', f'props_{i}_3'), vise, items[i]) for i in range(PACKS)]
    with ProcessPoolExecutor(2) as ex:                  # two at a time: the disk is the limit
        for line in ex.map(one_pack, jobs):
            print(line, flush=True)
    print(round(time.time() - t0), 's')


if __name__ == '__main__':
    a = sys.argv[2:]
    if sys.argv[1] == 'collect':
        collect(*a)
    else:
        table(*a[:6], list(zip(a[6::2], a[7::2])))

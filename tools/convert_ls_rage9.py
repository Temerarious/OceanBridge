"""Converts GTA V blocks to GTA VI add-ons with real per-material textures (see ls_rage9.py).

  python convert_ls_rage9.py --only vb_01,vb_02            a pilot: these archives only
  python convert_ls_rage9.py                               all twelve districts
Output goes to --out (stream/, textures/, los_santos_all.json), never straight into the game folder.
"""
import argparse
import concurrent.futures as cf
import hashlib
import io
import json
import os
import re
import struct
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import convert_los_santos as old  # noqa: E402  (district list, hashes, rotation)
import ls_rage9 as L  # noqa: E402

FLAT_BUMP = (0x984614F3CA6C6FD5, 0x46D71847)   # the game's own 4x4 flat normal map
PLAIN_SPEC = (0xAA3EEFF23A15DC75, 0xA082D829)  # the gloss map stock buildings pair with it
NO_DETAIL = (0x59932052CC65CBEE, 0xB2307B84)
SKIP = ('shadow', 'slod', 'lod', 'cable', 'fizz', 'occl', '_water', 'emissive')
SIZES = (64, 128, 256, 512, 1024)
W = {}
DISTRICTS = old.LOS_SANTOS_DISTRICTS + [('downtown', 'x64i.rpf/levels/gta5/_citye/downtown_01', 'downtown_metadata.rpf')]


def sh(cmd):
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors='replace')
    return r.returncode, r.stdout or '', r.stderr or ''


def ls(a, path):
    rc, out, _ = sh([a.openrage, '--game', a.gtav, 'ls', path])
    return [(q[-1].rstrip('/'), old.parse_size_bytes(q[1]) if len(q) > 2 else 0) for q in (x.split() for x in out.splitlines()) if q] if rc == 0 else []


# ---- worker ---------------------------------------------------------------------------------------

def start(vise, donors, pool_paths, out, shared):
    dw, zdr = L.tools(vise)
    import dgtex
    import ttpf
    ds = []
    for p in donors:
        ds.append(L.Donor(p, dw, zdr))
    ds.sort(key=lambda d: (len(d.slots), d.geometries))
    pools = []
    for p in pool_paths:
        d = ttpf.read_pool_directory(p)
        tpl = {}
        for k, r in zip(d['keys'], d['records']):
            f = ttpf.descriptor_fields(r)
            if ttpf.format_name(f['format']) == 'BC1_UNORM_SRGB' and f['width'] == f['height']:
                tpl.setdefault(f['width'], k)
        pools.append((d, dgtex.pool_rel_from_path(p), tpl))
    W.update(dw=dw, zdr=zdr, dgtex=dgtex, ttpf=ttpf, donors=ds, pools=pools, out=out, shared=shared)


def free_names(base, last_key, shard, batch=1 << 17, tries=400):
    """The first `base`_<number> whose game hash (mm3_64) sorts after the pool's keys and fits its shard:
    dgtex.allocate_add_name for many names at once."""
    import numpy as np
    u = np.uint64
    c1, c2 = u(0x87C37B91114253D5), u(0x4CF5AD432745937F)
    rot = lambda x, r: (x << u(r)) | (x >> u(64 - r))

    def fmix(k):
        k = (k ^ (k >> u(33))) * u(0xFF51AFD7ED558CCD)
        k = (k ^ (k >> u(33))) * u(0xC4CEB9FE1A85EC53)
        return k ^ (k >> u(33))
    head = (base + '_').encode()
    assert len(head) == 16
    k1, k2 = (np.array([int.from_bytes(head[i:i + 8], 'little')], u) for i in (0, 8))
    with np.errstate(over='ignore'):
        h1 = rot(k1 * c1, 31) * c2
        h1 = rot(h1, 27) * u(5) + u(0x52DCE729)
        h2 = rot(k2 * c2, 33) * c1
        h2 = (rot(h2, 31) + h1) * u(5) + u(0x38495AB5)
        for b in range(tries):
            n = np.arange(b * batch, (b + 1) * batch, dtype=np.int64)     # eight digits, so one tail for all
            t = np.zeros(batch, u)
            for i in range(8):
                t |= ((n // 10 ** (7 - i) % 10 + 48).astype(u)) << u(8 * i)
            a, c = h1 ^ (rot(t * c1, 31) * c2) ^ u(24), h2 ^ u(24)
            a = a + c
            c = c + a
            key = fmix(a) + fmix(c)
            ok = key > u(last_key)
            if shard is not None:
                ok &= (key & u(shard[1])) == u(shard[0])
            hit = np.nonzero(ok)[0]
            if len(hit):
                return f'{base}_{int(n[hit[0]]):08d}', int(key[hit[0]])
    raise ValueError(f'no free key after {last_key:016X}')


def image_info(img):
    from PIL import Image
    im = Image.open(io.BytesIO(img))
    a = im.convert('RGBA').getchannel('A')
    h = a.histogram()
    n = im.width * im.height
    return max(im.size), sum(h[:77]) / n


def texture(job):
    """One GTA V image -> one .dgtex. Returns (sha, key, name hash)."""
    sha, img, size = job
    from PIL import Image
    ttpf, dgtex = W['ttpf'], W['dgtex']
    pool, rel, tpl = W['pools'][int(sha[:4], 16) % len(W['pools'])]
    rec = pool['records'][pool['index_of'][tpl[size]]]
    f = ttpf.descriptor_fields(rec)
    buf = io.BytesIO()
    im = Image.open(io.BytesIO(img)).convert('RGB')
    im.save(buf, 'PNG')
    buf.seek(0)
    tile = ttpf.tile_for_mode(f['mode'])
    _, _, _, _, raw, lay = ttpf.encode_png(buf, f['format'], f['mips'], tile, size=(size, size))
    name, key = free_names('ls_' + sha[:12], pool['keys'][-1], dgtex.shard_of(rel))
    if key != dgtex.mm3_64(name):
        raise ValueError('the fast hash is not the game hash')
    h = dgtex.joaat(name)
    pieces = ttpf.template_pieces(pool, rec, len(raw)) or ttpf.level_pieces(lay)
    dgtex.write_dgtex(os.path.join(W['out'], 'textures', f'ls_{sha[:12]}.dgtex'), action=dgtex.ADD, key=key,
                      record=rec, align=tile, pool_rel=rel, data=raw, pieces=pieces)
    return sha, key, h


def picture(name, img, shared):
    """The material's image: its own, one from a shared dictionary, or a plain colour. -> (bytes, how)"""
    if img is not None:
        return img, 'own'
    p = shared.get(name.lower())
    if p:
        with open(p, 'rb') as f:
            return f.read(), 'shared'
    from PIL import Image
    b = io.BytesIO()
    Image.new('RGB', (8, 8), fallback_colour(name)).save(b, 'PNG')
    return b.getvalue(), 'plain'


def names_without(job):
    try:
        return [n for n, img, *_ in L.model_parts(job[1]) if img is None]
    except Exception:
        return []


def fallback_colour(name):
    n = name.lower()
    for words, c in ((('grass', 'lawn', 'hedge'), (74, 88, 48)), (('sand', 'beach'), (190, 170, 130)), (('dirt', 'mud', 'soil'), (110, 92, 70)),
                     (('road', 'tarmac', 'asphalt'), (72, 72, 72)), (('brick',), (140, 88, 70)), (('wood',), (120, 92, 64)),
                     (('glass', 'window'), (52, 62, 70)), (('metal', 'steel'), (120, 122, 125))):
        if any(w in n for w in words):
            return c
    return (150, 145, 136)


def prepare(job):
    """.glb -> the model's materials: which textures it needs and how much is left out."""
    stem, glb = job
    shared = W['shared']
    try:
        parts, need, dropped, blank = [], {}, 0, []
        for name, img, pos, nrm, uv, tris in L.model_parts(glb):
            img, how = picture(name, img, shared)
            if how == 'plain':
                blank.append(name)
            side, clear = image_info(img)
            if clear > .6:       # grime, leaks and cables: see-through overlays, not surfaces
                dropped += 1
                continue
            sha = hashlib.sha1(img).hexdigest()
            size = next((s for s in SIZES if s >= side), SIZES[-1])
            need[sha] = (img, size)
            parts.append((sha, pos, nrm, uv, tris))
        return stem, need, len(parts), dropped, blank, ''
    except Exception as e:
        return stem, {}, 0, 0, [], repr(e)[:160]


def convert(job):
    """Returns (stem, [(model name, lo, hi, triangles, draws)], error)"""
    stem, glb, keys = job
    import numpy as np
    try:
        parts = []
        for name, img, pos, nrm, uv, tris in L.model_parts(glb):
            img, _ = picture(name, img, W['shared'])
            sha = hashlib.sha1(img).hexdigest()
            if sha not in keys:
                continue
            q = L.fit_uvs(pos, nrm, uv, tris)
            if not len(q[3]):
                continue
            for piece in L.split_big(*q):
                parts.append((keys[sha], piece))
        if not parts:
            return stem, [], 'nothing solid in it'
        # parts too far from the origin for the format are left to the caller to see
        most = len(W['donors'][-1].slots)
        parts.sort(key=lambda p: -len(p[1][3]))
        out = []
        for i in range(0, len(parts), most):
            some = parts[i:i + most]
            donor = min((d for d in W['donors'] if len(d.slots) >= len(some)), key=lambda d: (d.geometries, len(d.data)))
            meshes = [(k, L.NMesh(*q)) for k, q in some]
            name = f'ls6_{stem}' + (f'_p{i // most + 1}' if i else '')
            data = L.build(donor, meshes, dict(consts=W['consts'], spec=PLAIN_SPEC, bump=FLAT_BUMP, detail=NO_DETAIL), W['dw'], W['zdr'])
            with open(os.path.join(W['out'], 'stream', 'addon', 'ls6', name + '.zdr'), 'wb') as f:
                f.write(data)
            P = np.concatenate([m.p for _, m in meshes])
            out.append((name, P.min(0).tolist(), P.max(0).tolist(), sum(len(m.tris) for _, m in meshes), donor.geometries))
        return stem, out, ''
    except BaseException as e:
        return stem, [], f'{type(e).__name__}: {e}'[:200]


def start2(vise, donors, out, consts, shared):
    start(vise, donors, [], out, shared)
    W['consts'] = consts


# ---- archetypes -----------------------------------------------------------------------------------

def archetypes(mt, donor, donor_model, models, far, flags=0x1020000, dicts=()):
    """One .ztyp with every new model, each with its own bounds: the donor's are those of a small camera."""
    m = mt.Meta(donor)
    arr, ptrs = mt._archetypes(m)
    p = mt._find(m, ptrs, donor_model)
    ib, lb = p & mt.BLOCK_MASK, m.u64(arr) & mt.BLOCK_MASK
    size = m.structs[m.blocks[ib - 1][0]][0]
    tpl = bytes(m.s[m.where(p, size):m.where(p, size) + size])
    F = {n: m.field('CBaseArchetypeDef', n) for n in ('lodDist', 'bbMin', 'bbMax', 'bsCentre', 'bsRadius')}
    first = mt._grow_block(m, ib, size, tpl * len(models))
    new = []
    for i, (name, lo, hi, *own_flags) in enumerate(models):
        q = ib | (first + i * size) << 20
        at = m.where(q, size)
        mt._rename(m, at, donor_model, name)
        c = [(x + y) / 2 for x, y in zip(lo, hi)]
        own = struct.unpack_from('<I', m.s, at + 120)[0]
        struct.pack_into('<I', m.s, at + 116, own)                                      # the game's own entries repeat their name here
        struct.pack_into('<I', m.s, at + m.field('CBaseArchetypeDef', 'physicsDictionary'), own)
        struct.pack_into('<I', m.s, at + m.field('CBaseArchetypeDef', 'flags'), own_flags[0] if own_flags else flags)  # big static scenery
        struct.pack_into('<f', m.s, at + F['lodDist'], far)
        struct.pack_into('<3f', m.s, at + F['bbMin'], *lo)
        struct.pack_into('<3f', m.s, at + F['bbMax'], *hi)
        struct.pack_into('<3f', m.s, at + F['bsCentre'], *c)
        struct.pack_into('<f', m.s, at + F['bsRadius'], sum((x - y) ** 2 for x, y in zip(hi, c)) ** .5)
        if name in dicts:                           # the model lies in a drawable dictionary: of the same name, or of the one that dicts gives
            import rhash
            struct.pack_into('<QQ', m.s, at + 24, rhash.mm3_64(dicts[name]) if isinstance(dicts, dict) else struct.unpack_from('<Q', m.s, at + 32)[0], 0)
            m.s[at + 132] = 3
        new.append(q)
    off = mt._grow_block(m, lb, 8, struct.pack(f'<{len(new)}Q', *new))
    struct.pack_into('<Q', m.s, arr, lb | off << 20)
    struct.pack_into('<HH', m.s, arr + 8, len(new), len(new))
    return mt.resource(bytes(m.s), 0x000B0000, 0x00000003)


def placements(a, root, meta, ex):
    found = {}
    files = [f for f, _ in ls(a, f'{root}/{meta}') if f.lower().endswith('.ymap') and 'interior' not in f.lower() and 'milo' not in f.lower()]
    for rc, xml, _ in ex.map(lambda f: sh([a.openrage, '--game', a.gtav, 'xml', f'{root}/{meta}/{f}']), files):
        if rc or not xml.strip().startswith('<'):
            continue
        for it in ET.fromstring(xml).findall('.//entities/Item'):
            n, p, r = (it.findtext('archetypeName') or '').strip().lower(), it.find('position'), it.find('rotation')
            if n and p is not None:
                q = [float(r.attrib.get(k, d)) for k, d in (('x', 0), ('y', 0), ('z', 0), ('w', 1))] if r is not None else [0, 0, 0, 1]
                found.setdefault(n, []).append([float(p.attrib[k]) for k in 'xyz'] + list(old.quat_to_euler_deg(*q)))
    return found


def main():
    ap = argparse.ArgumentParser()
    for n in ('openrage', 'gtav', 'gta6', 'vise-scripts', 'donor-dir', 'donor-typ', 'work', 'out'):
        ap.add_argument('--' + n, required=True)
    ap.add_argument('--only', default='', help='archive names, comma separated (vb_01,vb_02)')
    ap.add_argument('--districts', default='')
    ap.add_argument('--min-kb', type=int, default=8)
    ap.add_argument('--jobs', type=int, default=10)
    ap.add_argument('--offset', type=float, nargs=3, default=(10520.0, -1320.0, 0.0))
    a = ap.parse_args()
    t0 = time.time()
    say = lambda *x: print(f'[{time.time() - t0:6.1f}s]', *x, flush=True)
    only = {x.strip().lower() for x in a.only.split(',') if x.strip()}
    pick = {x.strip() for x in a.districts.split(',') if x.strip()}
    for d in ('stream/addon/ls6', 'textures'):
        os.makedirs(os.path.join(a.out, d), exist_ok=True)
    glbs = os.path.join(a.work, 'glb')
    os.makedirs(glbs, exist_ok=True)
    donors = [os.path.join(a.donor_dir, f) for f in sorted(os.listdir(a.donor_dir)) if f.endswith('.#dr')]
    consts = open(os.path.join(a.donor_dir, 'plain_consts.bin'), 'rb').read()
    pools = [os.path.join(a.gta6, 'data', 'ttdb', 'props', f'ttdb_props_{i}_3.ttpf') for i in range(4)]

    jobs, where = [], {}
    with cf.ThreadPoolExecutor(a.jobs) as th:
        for d, root, meta in DISTRICTS:
            if pick and d not in pick:
                continue
            top = [f for f, _ in ls(a, root) if f.endswith('.rpf')]
            metas = [f for f in top if 'metadata' in f]
            rpfs = [f for f in top if not any(k in f for k in ('metadata', 'occl', 'lod', 'instance')) and (not only or f[:-4].lower() in only)]
            if not rpfs:
                continue
            place = placements(a, root, metas[0] if metas else meta, th)
            for rpf, files in zip(rpfs, th.map(lambda r: ls(a, f'{root}/{r}'), rpfs)):
                for f, size in files:
                    stem = f[:-4].lower()
                    if not f.lower().endswith('.ydr') or size < a.min_kb * 1024 or any(k in stem for k in SKIP) or stem in where:
                        continue
                    at = place.get(stem) or place.get(f'hash_{old.joaat32(stem):08x}')
                    if at:
                        where[stem] = at
                        jobs.append((stem, f'{root}/{rpf}/{f}'))
        say(f'{len(jobs)} models with a place')

        def export(j):
            p = os.path.join(glbs, j[0] + '.glb')
            if not os.path.exists(p):
                sh([a.openrage, '--game', a.gtav, 'model', j[1], '-o', p])
            return (j[0], p) if os.path.exists(p) else None
        got = [x for x in th.map(export, jobs) if x]
    say(f'{len(got)} exported')

    index = json.load(open(os.path.join(HERE, 'gtav_textures.json')))['names']
    with cf.ProcessPoolExecutor(a.jobs) as ex:
        lost = {n.lower() for ns in ex.map(names_without, got, chunksize=4) for n in ns}
    dicts = sorted({index[n][0] for n in lost if n in index})
    ytds = os.path.join(a.work, 'ytd')

    def unpack(p):
        d = os.path.join(ytds, hashlib.sha1(p.encode()).hexdigest()[:16])
        if not os.path.exists(os.path.join(d, 'done')):
            sh([a.openrage, '--game', a.gtav, 'textures', p, '--export', d, '--png'])
            os.makedirs(d, exist_ok=True)
            open(os.path.join(d, 'done'), 'w').close()
        return d
    shared = {}
    with cf.ThreadPoolExecutor(a.jobs) as th:
        for p, d in zip(dicts, th.map(unpack, dicts)):
            have = {f[:-4].lower(): os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith('.png')}
            shared.update({n: have[n] for n in lost if n in index and index[n][0] == p and n in have})
    say(f'{len(lost)} materials without a texture of their own, {len(shared)} found in {len(dicts)} shared dictionaries')
    need, notes = {}, []
    with cf.ProcessPoolExecutor(a.jobs, initializer=start, initargs=(a.vise_scripts, [], pools, a.out, shared)) as ex:
        for stem, n, _, dropped, blank, err in ex.map(prepare, got, chunksize=4):
            need.update(n)
            if err:
                notes.append(f'{stem}: {err}')
            elif blank:
                notes.append(f'{stem}: plain colour for {", ".join(blank)}')
        say(f'{len(need)} different textures')
        keys = {s: (k, h) for s, k, h in ex.map(texture, [(s, i, z) for s, (i, z) in need.items()], chunksize=2)}
    say('textures written')
    models, props, tri = [], [], 0
    from collections import Counter
    draws = Counter()
    with cf.ProcessPoolExecutor(a.jobs, initializer=start2, initargs=(a.vise_scripts, donors, a.out, consts, shared)) as ex:
        L.tools(a.vise_scripts)
        import map_types
        from rhash import mm3_64
        for stem, made, err in ex.map(convert, [(s, p, keys) for s, p in got]):
            if err:
                notes.append(f'{stem}: {err}')
            for name, lo, hi, t, g in made:
                models.append((name, lo, hi))
                tri += t
                draws[g] += 1
                for x, y, z, rx, ry, rz in where[stem]:
                    props.append(dict(name=name, visual_hash64=f'0x{mm3_64(name):016X}', collision_hash64='0x0000000000000000',
                                      x=round(x + a.offset[0], 3), y=round(y + a.offset[1], 3), z=round(z + a.offset[2], 3),
                                      rx=round(rx, 3), ry=round(ry, 3), rz=round(rz, 3)))
    if len({x[0] for x in models}) != len(models):
        raise SystemExit('two models share a name')
    with open(os.path.join(a.out, 'stream', 'addon', 'ls6', 'los_santos_ls6.ztyp'), 'wb') as f:
        f.write(archetypes(map_types, open(a.donor_typ, 'rb').read(), 'prop_am_camera_action_01a', models, 900.0))
    with open(os.path.join(a.out, 'los_santos_all.json'), 'w', encoding='ascii') as f:
        json.dump({'format': 'gta6-ocean-bridge-addon-v1', 'props': props}, f, indent=1)
    with open(os.path.join(a.out, 'notes.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(notes))
    say(f'{len(models)} models, {len(props)} placements, {tri} triangles, donors {dict(draws)}, {len(notes)} notes')


if __name__ == '__main__':
    main()

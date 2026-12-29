"""Whole-Los-Santos GTA V Legacy -> GTA VI RAGE9 Add-On Map Converter & 2048x2048 Atlas Baker.

Converts all 12 Los Santos districts across x64j..x64m.rpf into:
  1. Native GTA VI .zdr drawables (mods/stream/addon/ls/*.zdr) using a single packed
     los_santos_all.ztyp (consumes ONLY 1 .ztyp pool slot out of 1,176 free!).
  2. One sharpened 2048x2048 BC1_UNORM_SRGB .dgtex texture atlas per district
     (mods/textures/ls_<district>_atlas.dgtex + shared gtav_white_tint.dgtex) bound to shader 0.
  3. Zero-rotation translated placement manifest (addons/los_santos_all.json) anchored at
     (+10520, -1320, 0) so Vespucci Coastal Boulevard ties directly into the Ocean Bridge terminus
     while preserving 100% North/South/East/West directional integrity.
"""
import argparse
import concurrent.futures
import json
import math
import os
import re
import struct
import subprocess
import sys
import xml.etree.ElementTree as ET

from PIL import Image, ImageFilter

# All 12 Los Santos districts (West Coast -> Downtown -> Hollywood -> South Central -> Port/Industrial)
LOS_SANTOS_DISTRICTS = [
    ('venice',     'x64m.rpf/levels/gta5/_cityw/venice_01',     'venice_metadata.rpf'),
    ('santamon',   'x64m.rpf/levels/gta5/_cityw/santamon_01',   'santamon_metadata.rpf'),
    ('sanpedro',   'x64m.rpf/levels/gta5/_cityw/sanpedro_01',   'sanpedro_metadata.rpf'),
    ('airport',    'x64l.rpf/levels/gta5/_cityw/airport_01',    'airport_metadata.rpf'),
    ('beverly',    'x64l.rpf/levels/gta5/_cityw/beverly_01',    'beverly_metadata.rpf'),
    ('koreatown',  'x64l.rpf/levels/gta5/_cityw/koreatown_01',  'koreatown_metadata.rpf'),
    ('sunset',     'x64l.rpf/levels/gta5/_citye/sunset',        'sunset_metadata.rpf'),
    ('hollywood',  'x64j.rpf/levels/gta5/_citye/hollywood_01',  'hollywood_metadata.rpf'),
    ('scentral',   'x64k.rpf/levels/gta5/_citye/scentral_01',   'scentral_metadata.rpf'),
    ('port',       'x64k.rpf/levels/gta5/_citye/port_01',       'port_metadata.rpf'),
    ('indust1',    'x64j.rpf/levels/gta5/_citye/indust_01',     'indust_01_metadata.rpf'),
    ('indust2',    'x64j.rpf/levels/gta5/_citye/indust_02',     'indust_02_metadata.rpf'),
]

COMP_FMT = {5120: ('b', 1), 5121: ('B', 1), 5122: ('h', 2), 5123: ('H', 2), 5125: ('I', 4), 5126: ('f', 4)}
TYPE_CNT = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}


def joaat32(s: str) -> int:
    h = 0
    for b in s.lower().encode('ascii'):
        h = (h + b) & 0xFFFFFFFF
        h = (h + (h << 10)) & 0xFFFFFFFF
        h ^= (h >> 6)
    h = (h + (h << 3)) & 0xFFFFFFFF
    h ^= (h >> 11)
    return (h + (h << 15)) & 0xFFFFFFFF


def quat_to_euler_deg(qx: float, qy: float, qz: float, qw: float):
    sinr = 2.0 * (qw * qx + qy * qz)
    cosr = 1.0 - 2.0 * (qx * qx + qy * qy)
    roll = math.atan2(sinr, cosr)
    sinp = 2.0 * (qw * qy - qz * qx)
    pitch = math.copysign(math.pi / 2.0, sinp) if abs(sinp) >= 1.0 else math.asin(sinp)
    siny = 2.0 * (qw * qz + qx * qy)
    cosy = 1.0 - 2.0 * (qy * qy + qz * qz)
    yaw = math.atan2(siny, cosy)
    r2d = 180.0 / math.pi
    return (roll * r2d, pitch * r2d, yaw * r2d)


def run_cmd(cmd):
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return res.returncode, res.stdout or '', res.stderr or ''


def parse_size_bytes(tok: str) -> int:
    m = re.match(r'^([0-9.]+)([KMG]?B?)$', tok.strip().upper())
    if not m:
        return 0
    v, u = float(m.group(1)), m.group(2)
    if u.startswith('K'):
        return int(v * 1024)
    if u.startswith('M'):
        return int(v * 1024 * 1024)
    if u.startswith('G'):
        return int(v * 1024 * 1024 * 1024)
    return int(v)


def read_accessor(gltf, bin_data, idx):
    acc = gltf['accessors'][idx]
    bv = gltf['bufferViews'][acc['bufferView']]
    offset = bv.get('byteOffset', 0) + acc.get('byteOffset', 0)
    fmt_c, sz = COMP_FMT[acc['componentType']]
    cnt = TYPE_CNT[acc['type']]
    stride = bv.get('byteStride', sz * cnt)
    pack_fmt = '<' + fmt_c * cnt
    return [
        vals[0] if cnt == 1 else vals
        for i in range(acc['count'])
        for vals in [struct.unpack_from(pack_fmt, bin_data, offset + i * stride)]
    ]


def glb_to_atlas_obj(glb_path, obj_path, num_tiles=16, grid=4):
    raw = open(glb_path, 'rb').read()
    magic, _, length = struct.unpack_from('<III', raw, 0)
    if magic != 0x46546C67:
        return False
    pos, gltf, bin_data = 12, None, b''
    while pos < length:
        clen, ctype = struct.unpack_from('<II', raw, pos)
        pos += 8
        chunk = raw[pos:pos + clen]
        pos += clen
        if ctype == 0x4E4F534A:
            gltf = json.loads(chunk.decode('utf-8'))
        elif ctype == 0x004E4942:
            bin_data = chunk
    if not gltf:
        return False

    all_v, all_vn, all_vt, faces = [], [], [], []
    v_base = vn_base = vt_base = 1
    tile_count = max(1, min(num_tiles, grid * grid))
    pad = 0.015
    prim_idx = 0

    for mesh in gltf.get('meshes', []):
        for prim in mesh.get('primitives', []):
            if prim.get('mode', 4) != 4:
                continue
            attrs = prim['attributes']
            if 'POSITION' not in attrs:
                continue
            positions = read_accessor(gltf, bin_data, attrs['POSITION'])
            normals = read_accessor(gltf, bin_data, attrs['NORMAL']) if 'NORMAL' in attrs else [(0.0, 0.0, 1.0)] * len(positions)
            uvs = read_accessor(gltf, bin_data, attrs['TEXCOORD_0']) if 'TEXCOORD_0' in attrs else [(0.5, 0.5)] * len(positions)
            indices = read_accessor(gltf, bin_data, prim['indices']) if 'indices' in prim else list(range(len(positions)))

            mat_idx = prim.get('material', prim_idx)
            slot = (mat_idx if mat_idx >= 0 else prim_idx) % tile_count
            col, row = slot % grid, slot // grid
            u0, u1 = (col + pad) / grid, (col + 1.0 - pad) / grid
            v0, v1 = (row + pad) / grid, (row + 1.0 - pad) / grid

            all_v.extend(positions)
            all_vn.extend(normals)
            for u, v in uvs:
                fu, fv = u - math.floor(u), v - math.floor(v)
                all_vt.append((u0 + fu * (u1 - u0), 1.0 - (v0 + fv * (v1 - v0))))

            for i in range(0, len(indices) - 2, 3):
                i0, i1, i2 = indices[i], indices[i + 1], indices[i + 2]
                faces.append((v_base + i0, vt_base + i0, vn_base + i0,
                              v_base + i1, vt_base + i1, vn_base + i1,
                              v_base + i2, vt_base + i2, vn_base + i2))
            v_base += len(positions)
            vn_base += len(normals)
            vt_base += len(uvs)
            prim_idx += 1

    if not faces or len(all_v) > 65000:
        return False

    with open(obj_path, 'w', encoding='ascii') as f:
        for x, y, z in all_v:
            f.write(f'v {x:.3f} {y:.3f} {z:.3f}\n')
        for u, v in all_vt:
            f.write(f'vt {u:.5f} {v:.5f}\n')
        for nx, ny, nz in all_vn:
            f.write(f'vn {nx:.3f} {ny:.3f} {nz:.3f}\n')
        f.write('usemtl atlas\n')
        for t in faces:
            f.write(f'f {t[0]}/{t[1]}/{t[2]} {t[3]}/{t[4]}/{t[5]} {t[6]}/{t[7]}/{t[8]}\n')
    return True


def make_multi_ztyp(map_types_mod, donor_typ_bytes: bytes, donor_model: str, new_models: list[str]) -> bytes:
    """Packs ALL new_models into ONE single .ztyp Meta resource (consumes only 1 ztyp pool slot!)."""
    m = map_types_mod.Meta(donor_typ_bytes)
    arr, ptrs = map_types_mod._archetypes(m)
    p = map_types_mod._find(m, ptrs, donor_model)
    if p is None:
        raise RuntimeError(f'Donor model {donor_model} not found in donor .#typ')
    item_block = p & map_types_mod.BLOCK_MASK
    list_block = m.u64(arr) & map_types_mod.BLOCK_MASK
    size = m.structs[m.blocks[item_block - 1][0]][0]
    item_at = m.where(p, size)
    template = bytes(m.s[item_at:item_at + size])

    # Clone N archetype records in one bulk _grow_block call
    extra_items = template * len(new_models)
    first_off = map_types_mod._grow_block(m, item_block, size, extra_items)

    # Also raise lodDist on every cloned archetype so city blocks remain visible across streets
    f_lod = m.field('CBaseArchetypeDef', 'lodDist')
    new_ptrs = []
    for i, name in enumerate(new_models):
        rec_ptr = item_block | ((first_off + i * size) << 20)
        at = m.where(rec_ptr, size)
        map_types_mod._rename(m, at, donor_model, name)
        struct.pack_into('<f', m.s, at + f_lod, 550.0)
        new_ptrs.append(rec_ptr)

    # Point CMapTypes.archetypes at ONLY our N new archetypes
    list_off = map_types_mod._grow_block(m, list_block, 8, struct.pack(f'<{len(new_ptrs)}Q', *new_ptrs))
    struct.pack_into('<Q', m.s, arr, list_block | (list_off << 20))
    struct.pack_into('<HH', m.s, arr + 8, len(new_ptrs), len(new_ptrs))
    return bytes(m.s)


def build_district_atlas(openrage, gtav, d_root, rpf_names, tex_dir, out_png):
    os.makedirs(tex_dir, exist_ok=True)
    dds_list = []
    for rpf in rpf_names[:8]:
        rc, ls_txt, _ = run_cmd([openrage, '--game', gtav, 'ls', f'{d_root}/{rpf}'])
        if rc != 0:
            continue
        for line in ls_txt.splitlines():
            parts = line.split()
            if not parts:
                continue
            fn = parts[-1]
            if fn.lower().endswith('.ytd') and 'lod' not in fn.lower():
                run_cmd([openrage, '--game', gtav, 'textures', f'{d_root}/{rpf}/{fn}', '--export', tex_dir])
                break
        dds_list = [
            os.path.join(tex_dir, f) for f in sorted(os.listdir(tex_dir))
            if f.lower().endswith('.dds') and not any(x in f.lower() for x in ('_n.', '_s.', '_spec', '_bump'))
        ]
        if len(dds_list) >= 16:
            break

    atlas = Image.new('RGB', (2048, 2048), (175, 170, 160))
    loaded = []
    for p in dds_list[:16]:
        try:
            im = Image.open(p).convert('RGB').resize((512, 512), Image.Resampling.LANCZOS)
            im = im.filter(ImageFilter.UnsharpMask(radius=1.1, percent=115, threshold=3))
            loaded.append(im)
        except Exception:
            continue
    if loaded:
        for i in range(16):
            atlas.paste(loaded[i % len(loaded)], ((i % 4) * 512, (i // 4) * 512))
    atlas.save(out_png)
    return len(loaded)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--openrage', required=True)
    ap.add_argument('--gtav', required=True)
    ap.add_argument('--gta6', required=True)
    ap.add_argument('--vise-scripts', required=True)
    ap.add_argument('--donor-dr', required=True)
    ap.add_argument('--donor-typ', required=True)
    ap.add_argument('--work-dir', required=True)
    ap.add_argument('--vibe-stream', required=True)
    ap.add_argument('--vibe-textures', required=True)
    ap.add_argument('--out-json', required=True)
    ap.add_argument('--per-district', type=int, default=35, help='Top largest structural blocks per district')
    ap.add_argument('--offset-x', type=float, default=10520.0)
    ap.add_argument('--offset-y', type=float, default=-1320.0)
    ap.add_argument('--offset-z', type=float, default=0.0)
    a = ap.parse_args()

    sp_dir = os.path.join(a.vise_scripts, 'stream-prop')
    st_dir = os.path.join(a.vise_scripts, 'stream-texture')
    sys.path.insert(0, sp_dir)
    sys.path.insert(0, st_dir)
    import drawable_write  # noqa: E402
    import map_types  # noqa: E402
    import mesh as sp_mesh  # noqa: E402
    import rsc8  # noqa: E402
    from rhash import mm3_64  # noqa: E402

    st_py = os.path.join(st_dir, 'stream_texture.py')
    pool_path = os.path.join(a.gta6, 'data', 'ttdb', 'weapons', 'ttdb_weapons.ttpf')
    tpl_atlas = '0x863BEAB8B8E16DA8'  # 2048x2048 BC1_UNORM_SRGB
    tpl_white = '0x4AFA6C525B955E6C'  # 4x4 BC1_UNORM_SRGB

    out_ls_dir = os.path.join(a.vibe_stream, 'addon', 'ls')
    os.makedirs(out_ls_dir, exist_ok=True)
    os.makedirs(a.vibe_textures, exist_ok=True)
    os.makedirs(a.work_dir, exist_ok=True)

    donor_dr = open(a.donor_dr, 'rb').read()
    donor_typ = open(a.donor_typ, 'rb').read()
    dr_sys_flags, dr_gfx_flags = (0x00005DAB, 0x00011D71)
    typ_sys_flags, typ_gfx_flags = (0x000B0000, 0x00000003)

    # 1. Shared 4x4 white TintPaletteTex
    white_png = os.path.join(a.work_dir, 'white_4x4.png')
    Image.new('RGB', (4, 4), (255, 255, 255)).save(white_png)
    white_dg = os.path.join(a.vibe_textures, 'ls_white_tint.dgtex')
    rc, out_w, err_w = run_cmd([sys.executable, st_py, 'add', '--pool', pool_path, '--template', tpl_white,
                                '--png', white_png, '--name', 'ls_white_tint', '--out', white_dg])
    m_w = re.search(r"added texture '([^']+)'", out_w)
    white_tex_name = m_w.group(1) if m_w else ''
    print(f'[tint] {white_tex_name}')

    all_models = []
    all_placements = []
    seen_names = set()

    for d_name, d_root, meta_rpf in LOS_SANTOS_DISTRICTS:
        print(f'\n=== District: {d_name} ({d_root}) ===')
        rc, ls_root, _ = run_cmd([a.openrage, '--game', a.gtav, 'ls', d_root])
        if rc != 0:
            print(f'  [skip] cannot list {d_root}')
            continue
        rpf_names = [
            line.split()[-1].rstrip('/')
            for line in ls_root.splitlines()
            if line.split() and line.split()[-1].rstrip('/').lower().endswith('.rpf')
            and 'metadata' not in line.lower() and 'occl' not in line.lower()
            and 'lod' not in line.lower() and 'instance' not in line.lower()
        ]

        # Locate actual metadata rpf name if slightly different
        meta_candidates = [
            line.split()[-1].rstrip('/')
            for line in ls_root.splitlines()
            if 'metadata' in line.lower() and '.rpf' in line.lower()
        ]
        actual_meta = meta_candidates[0] if meta_candidates else meta_rpf

        # Bake 1 shared 2048x2048 .dgtex atlas for this district
        d_work = os.path.join(a.work_dir, d_name)
        os.makedirs(d_work, exist_ok=True)
        atlas_png = os.path.join(d_work, f'ls_{d_name}_atlas.png')
        n_tiles = build_district_atlas(a.openrage, a.gtav, d_root, rpf_names, os.path.join(d_work, 'tex'), atlas_png)
        atlas_dg = os.path.join(a.vibe_textures, f'ls_{d_name}_atlas.dgtex')
        rc, out_a, err_a = run_cmd([sys.executable, st_py, 'add', '--pool', pool_path, '--template', tpl_atlas,
                                    '--png', atlas_png, '--name', f'ls_{d_name}_atlas', '--out', atlas_dg])
        m_a = re.search(r"added texture '([^']+)'", out_a)
        atlas_tex_name = m_a.group(1) if m_a else ''
        print(f'  [atlas] {n_tiles} GTA V textures -> 2048x2048 {atlas_tex_name}')

        # Index .ymap placements in this district's metadata RPF
        ymap_map = {}
        rc_m, meta_ls, _ = run_cmd([a.openrage, '--game', a.gtav, 'ls', f'{d_root}/{actual_meta}'])
        ymap_files = [
            line.split()[-1] for line in meta_ls.splitlines()
            if line.split() and line.split()[-1].lower().endswith('.ymap')
            and 'interior' not in line.lower() and 'milo' not in line.lower()
        ]
        for yf in ymap_files:
            rc_x, xml_txt, _ = run_cmd([a.openrage, '--game', a.gtav, 'xml', f'{d_root}/{actual_meta}/{yf}'])
            if rc_x != 0 or not xml_txt.strip().startswith('<'):
                continue
            try:
                root = ET.fromstring(xml_txt)
            except Exception:
                continue
            for item in root.findall('.//entities/Item'):
                arch = (item.findtext('archetypeName') or '').strip().lower()
                pos_el = item.find('position')
                if not arch or pos_el is None:
                    continue
                rot_el = item.find('rotation')
                rx = ry = rz = 0.0
                if rot_el is not None:
                    rx, ry, rz = quat_to_euler_deg(
                        float(rot_el.attrib.get('x', 0)), float(rot_el.attrib.get('y', 0)),
                        float(rot_el.attrib.get('z', 0)), float(rot_el.attrib.get('w', 1)),
                    )
                ymap_map.setdefault(arch, []).append((
                    float(pos_el.attrib['x']), float(pos_el.attrib['y']), float(pos_el.attrib['z']),
                    rx, ry, rz,
                ))

        # Collect largest matched .ydr drawables across this district's RPFs
        candidates = []
        for rpf in rpf_names:
            rc_r, r_ls, _ = run_cmd([a.openrage, '--game', a.gtav, 'ls', f'{d_root}/{rpf}'])
            if rc_r != 0:
                continue
            for line in r_ls.splitlines():
                parts = line.split()
                if len(parts) < 4 or not parts[-1].lower().endswith('.ydr'):
                    continue
                fn = parts[-1]
                stem = fn[:-4].lower()
                if any(k in stem for k in ('shadow', 'slod', 'lod', 'cable', 'decal', 'fizz')):
                    continue
                sz = parse_size_bytes(parts[1])
                if sz < 60 * 1024:
                    continue
                h_hex = f'hash_{joaat32(stem):08x}'
                ents = ymap_map.get(stem) or ymap_map.get(h_hex)
                if ents:
                    candidates.append((sz, stem, f'{d_root}/{rpf}/{fn}', ents))

        candidates.sort(reverse=True)
        picked = candidates[:a.per_district]
        print(f'  [scan] {len(ymap_map)} ymap archetypes, {len(candidates)} matched HD blocks -> converting top {len(picked)}')

        def convert_one(entry):
            sz, stem, ydr_vpath, ents = entry
            addon_name = f'ls_{stem}'
            if addon_name in seen_names:
                return None
            glb_p = os.path.join(d_work, f'{stem}.glb')
            obj_p = os.path.join(d_work, f'{stem}.obj')
            zdr_p = os.path.join(out_ls_dir, f'{addon_name}.zdr')

            if os.path.exists(zdr_p) and os.path.getsize(zdr_p) > 4096:
                return (addon_name, ents)
            rc_e, _, _ = run_cmd([a.openrage, '--game', a.gtav, 'model', ydr_vpath, '-o', glb_p])
            if rc_e != 0 or not os.path.exists(glb_p):
                return None
            if not glb_to_atlas_obj(glb_p, obj_p, max(1, n_tiles), grid=4):
                return None
            try:
                m_obj = sp_mesh.read_obj(obj_p, {})
                lod_parts = [[(0, m_obj)]]
                zdr_bytes = drawable_write.transplant(
                    donor_dr, dr_sys_flags, dr_gfx_flags, lod_parts, 0, [300.0, 550.0, 900.0, 9998.0]
                )
                with open(zdr_p, 'wb') as f:
                    f.write(zdr_bytes)
                if atlas_tex_name:
                    run_cmd([sys.executable, st_py, 'slot', zdr_p, '--slot', 'DiffuseTex', '--texture', atlas_tex_name])
                if white_tex_name:
                    run_cmd([sys.executable, st_py, 'slot', zdr_p, '--slot', '0x2C8D7182', '--texture', white_tex_name])
            except BaseException as exc:
                print(f'    [skip] {addon_name}: {exc}')
                return None
            # Clean up intermediate .glb/.obj to keep disk tidy
            for tmp in (glb_p, obj_p):
                try:
                    os.remove(tmp)
                except OSError:
                    pass
            return (addon_name, ents)

        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            results = list(ex.map(convert_one, picked))

        ok_cnt = 0
        for r in results:
            if not r:
                continue
            addon_name, ents = r
            if addon_name in seen_names:
                continue
            seen_names.add(addon_name)
            all_models.append(addon_name)
            h64 = mm3_64(addon_name)
            for (x, y, z, rx, ry, rz) in ents:
                all_placements.append({
                    'name': addon_name,
                    'visual_hash64': f'0x{h64:016X}',
                    'collision_hash64': '0x0000000000000000',
                    'x': round(x + a.offset_x, 2),
                    'y': round(y + a.offset_y, 2),
                    'z': round(z + a.offset_z, 2),
                    'rx': round(rx, 2),
                    'ry': round(ry, 2),
                    'rz': round(rz, 2),
                })
            ok_cnt += 1
        print(f'  [done] {d_name}: {ok_cnt} blocks converted (running total={len(all_models)} models, {len(all_placements)} placements)')

    # 2. Pack ALL Los Santos archetypes into ONE single .ztyp (uses ONLY 1 pool slot!)
    if all_models:
        packed_sys = make_multi_ztyp(map_types, donor_typ, 'prop_am_camera_action_01a', all_models)
        ztyp_bytes = map_types.resource(packed_sys, typ_sys_flags, typ_gfx_flags)
        ztyp_path = os.path.join(out_ls_dir, 'los_santos_all.ztyp')
        with open(ztyp_path, 'wb') as f:
            f.write(ztyp_bytes)
        print(f'\n[ztyp] Packed {len(all_models)} Los Santos archetypes into 1 file: {ztyp_path} ({len(ztyp_bytes)//1024} KB)')

    # 3. Write unified Los Santos add-on placement manifest
    os.makedirs(os.path.dirname(a.out_json), exist_ok=True)
    with open(a.out_json, 'w', encoding='ascii') as f:
        json.dump({'format': 'gta6-ocean-bridge-addon-v1', 'props': all_placements}, f, indent=2)
    print(f'=== ALL LOS SANTOS COMPLETE: {len(all_models)} .zdr models, {len(all_placements)} placements -> {a.out_json} ===')


if __name__ == '__main__':
    main()

"""Upgrades flat normal (BUMP) slots, bumpiness intensity, and matte road roughness in built
.zdr/.zdd files in-place using verified native PBR maps.

Leaves DIFFUSE (all painted street markings and signage), geometry, and slot counts
completely untouched (0 slot delta).

Usage: ls_upgrade_bumps.py <match.json> <VISE scripts dir> <addon folder> [addon folder ...]
"""
import glob
import json
import os
import struct
import sys
import time
from concurrent.futures import ProcessPoolExecutor

# Verified non-flat native normal maps (key, short_hash) from base title materials
KIND_BUMP = {
    "asphalt":    (0x4A18EB507CAEF2C4, 0x00000000),  # resolved from match/materials if available
    "soil":       (0xD8A23194130CBDF1, 0x00000000),
    "grass":      (0x0DAC279EBDCC8F60, 0x00000000),
    "sand":       (0x0DAC279EBDCC8F60, 0x00000000),
    "gravel":     (0x387AFF08D3984639, 0x00000000),
    "concrete":   (0x22C6FE25972AA37F, 0x00000000),
    "slabs":      (0x22C6FE25972AA37F, 0x00000000),
    "brick":      (0x9F5F94E771B829BC, 0x00000000),
    "blocks":     (0x9F5F94E771B829BC, 0x00000000),
    "plaster":    (0xD647ED98BEA58E7A, 0x00000000),
    "oldplaster": (0xD647ED98BEA58E7A, 0x00000000),
}

# Target shader bumpiness (consts[3]) per surface kind for crisp tactile relief
KIND_BUMPINESS = {
    "asphalt":    1.25,
    "soil":       1.30,
    "gravel":     1.30,
    "grass":      1.05,
    "sand":       1.10,
    "concrete":   1.15,
    "slabs":      1.10,
    "brick":      1.30,
    "blocks":     1.25,
    "plaster":    0.90,
    "oldplaster": 1.05,
    "planks":     1.10,
    "ribbed":     1.15,
    "siding":     1.05,
    "tiles":      1.00,
    "shutter":    1.00,
}

FLAT_BUMP_KEYS = {
    520026030500568887,       # stock flat bump #1
    0x984614F3CA6C6FD5,       # stock flat bump #2 (used on stock[30]/stock[192])
}

UPGRADE_KINDS = set(KIND_BUMPINESS.keys())


def build_maps(match_path: str):
    m = json.load(open(match_path, encoding="utf-8"))
    # Collect verified non-flat (bump_key, bump_hash) and matte (spec_key, spec_hash) from match.json
    import collections
    by_kind_bump = collections.defaultdict(collections.Counter)
    by_kind_spec = collections.defaultdict(collections.Counter)
    key_to_hash = {}
    for t in m["table"]:
        k = t.get("kind", "")
        b = tuple(t["bump"]) if "bump" in t else None
        sp = tuple(t["spec"]) if "spec" in t else None
        if b:
            key_to_hash[int(b[0])] = int(b[1])
            if not t.get("own") and int(b[0]) not in FLAT_BUMP_KEYS and k in UPGRADE_KINDS:
                by_kind_bump[k][b] += 1
        if sp and not t.get("own") and k in ("soil", "gravel", "concrete"):
            by_kind_spec[k][sp] += 1

    kind_bump = {}
    for k in UPGRADE_KINDS:
        pref_k = KIND_BUMP.get(k, (0, 0))[0]
        if pref_k and pref_k in key_to_hash:
            kind_bump[k] = (pref_k, key_to_hash[pref_k])
        elif by_kind_bump[k]:
            kind_bump[k] = by_kind_bump[k].most_common(1)[0][0]

    # Matte rough specular map for roads/asphalt/soil so tarmac never looks like glossy plastic
    matte_spec = None
    for k in ("gravel", "soil", "concrete"):
        if by_kind_spec[k]:
            matte_spec = by_kind_spec[k].most_common(1)[0][0]
            break

    dif_to_info = {}
    for t in m["table"]:
        k = t.get("kind", "")
        if k in kind_bump and "dif" in t:
            dif_to_info[int(t["dif"][0])] = (
                kind_bump[k],
                KIND_BUMPINESS[k],
                matte_spec if k in ("asphalt", "soil", "gravel") else None,
            )
    return dif_to_info, kind_bump


def _init_worker(vise_scripts: str, dif_to_info: dict):
    global DW, ZDR, DIF_TO_INFO, DIFFUSE, BUMP, SPECULAR, BUILDING_SHADER, CONST_AT, CONST_LEN
    repo_tools = os.path.dirname(os.path.abspath(__file__))
    if repo_tools not in sys.path:
        sys.path.insert(0, repo_tools)
    import ls_rage9 as L
    DW, ZDR = L.tools(vise_scripts)
    DIFFUSE, BUMP, SPECULAR = L.DIFFUSE, L.BUMP, L.SPECULAR
    BUILDING_SHADER, CONST_AT, CONST_LEN = L.BUILDING_SHADER, L.CONST_AT, L.CONST_LEN
    DIF_TO_INFO = dif_to_info


def _patch_drawable(r, d) -> int:
    sl = r.sp(d.group + 16)
    changed = 0
    for s in range(d.shader_count):
        if s >= len(d.shader_names) or d.shader_names[s] != BUILDING_SHADER:
            continue
        sh = r.sp(sl + s * 8)
        t = DW.texture_records(r, sh)
        dif_at = t.get(DIFFUSE)
        bump_at = t.get(BUMP)
        if dif_at is None or bump_at is None:
            continue
        dif_k = struct.unpack_from("<Q", r.sys, dif_at + 8)[0]
        info = DIF_TO_INFO.get(dif_k)
        if info is None:
            continue
        (new_k, new_h), target_bumpiness, matte_spec = info
        slot_changed = False

        cur_bump_k = struct.unpack_from("<Q", r.sys, bump_at + 8)[0]
        if cur_bump_k in FLAT_BUMP_KEYS or cur_bump_k != new_k:
            struct.pack_into("<I", r.sys, bump_at - 8, new_h)
            struct.pack_into("<Q", r.sys, bump_at + 8, new_k)
            slot_changed = True

        # Replace glossy specular on asphalt/soil/gravel with matte rough native specular
        if matte_spec is not None:
            spec_at = t.get(SPECULAR)
            if spec_at is not None:
                sk, shash = matte_spec
                cur_sk = struct.unpack_from("<Q", r.sys, spec_at + 8)[0]
                if cur_sk != sk:
                    struct.pack_into("<I", r.sys, spec_at - 8, shash)
                    struct.pack_into("<Q", r.sys, spec_at + 8, sk)
                    slot_changed = True

        # Boost shader bumpiness (consts[3]) and enable high-frequency micro-detail (consts[44..47])
        cptr = r.sp(sh + 8)
        if cptr is not None and cptr + CONST_AT + CONST_LEN <= len(r.sys):
            b_off = cptr + CONST_AT + 3 * 4
            cur_b = struct.unpack_from("<f", r.sys, b_off)[0]
            if 0.05 <= cur_b < target_bumpiness - 0.05:
                struct.pack_into("<f", r.sys, b_off, float(target_bumpiness))
                slot_changed = True
            # Enable DETAIL micro-grain map intensity (consts[44], consts[45]) & tiling (consts[46], consts[47])
            d44_off = cptr + CONST_AT + 44 * 4
            d45_off = cptr + CONST_AT + 45 * 4
            d46_off = cptr + CONST_AT + 46 * 4
            d47_off = cptr + CONST_AT + 47 * 4
            cur_44 = struct.unpack_from("<f", r.sys, d44_off)[0]
            cur_45 = struct.unpack_from("<f", r.sys, d45_off)[0]
            want_44 = 0.65 if matte_spec is not None else 0.35
            want_45 = 0.85 if matte_spec is not None else 0.45
            if cur_44 < want_44 - 0.05 or cur_45 < want_45 - 0.05:
                struct.pack_into("<f", r.sys, d44_off, float(want_44))
                struct.pack_into("<f", r.sys, d45_off, float(want_45))
                if matte_spec is not None:
                    struct.pack_into("<f", r.sys, d46_off, 20.0)
                    struct.pack_into("<f", r.sys, d47_off, 20.0)
                slot_changed = True

        if slot_changed:
            changed += 1
    return changed


def _patch_file(path: str) -> tuple[int, int, str]:
    try:
        raw = open(path, "rb").read()
        if len(raw) < 32 or raw[:4] != b"RSC8":
            return 0, 0, ""
        sys_size = struct.unpack_from("<I", raw, 8)[0] & 0x7FFFFFF0
        if 16 + sys_size > len(raw):
            return 0, 0, ""
        sys_buf = bytearray(raw[16 : 16 + sys_size])
        r = ZDR.Resource(bytes(raw[:16]) + bytes(sys_buf), sys_size)
        r.sys = sys_buf

        changed = 0
        if path.lower().endswith(".zdd"):
            count = struct.unpack_from("<H", r.sys, 0x38)[0]
            arr_ptr = r.sp(0x30)
            for i in range(count):
                d_off = r.sp(arr_ptr + 8 * i)
                d = ZDR.Drawable(r, d_off)
                changed += _patch_drawable(r, d)
        else:
            d = ZDR.Drawable(r)
            changed += _patch_drawable(r, d)

        if changed > 0:
            out = raw[:16] + bytes(r.sys) + raw[16 + sys_size :]
            tmp = path + ".tmp"
            with open(tmp, "wb") as f:
                f.write(out)
            os.replace(tmp, path)
        return 1 if changed > 0 else 0, changed, ""
    except Exception as e:
        return 0, 0, f"{os.path.basename(path)}: {e}"


def main():
    if len(sys.argv) < 4:
        print("Usage: ls_upgrade_bumps.py <match.json> <VISE scripts> <addon_dir> [addon_dir ...]")
        sys.exit(2)
    t0 = time.time()
    match_path, vise_scripts = sys.argv[1], sys.argv[2]
    dirs = sys.argv[3:]
    dif_to_info, kind_bump = build_maps(match_path)
    print(f"Loaded {len(dif_to_info)} upgradeable diffuse->PBR mappings across {len(kind_bump)} kinds", flush=True)

    files = []
    for d in dirs:
        files.extend(sorted(glob.glob(os.path.join(d, "*.zdr"))))
        files.extend(sorted(glob.glob(os.path.join(d, "*.zdd"))))
    print(f"Scanning {len(files)} .zdr/.zdd files...", flush=True)

    files_patched = 0
    slots_patched = 0
    errors = []
    with ProcessPoolExecutor(max_workers=8, initializer=_init_worker, initargs=(vise_scripts, dif_to_info)) as ex:
        for fp, sp, err in ex.map(_patch_file, files, chunksize=32):
            files_patched += fp
            slots_patched += sp
            if err:
                errors.append(err)
    print(f"Upgraded {slots_patched} PBR shader slots across {files_patched}/{len(files)} files in {time.time() - t0:.1f}s (errors={len(errors)})", flush=True)
    if errors:
        print("First 5 errors:", errors[:5], flush=True)


if __name__ == "__main__":
    main()

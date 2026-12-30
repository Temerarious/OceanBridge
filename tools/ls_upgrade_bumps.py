"""Upgrades flat normal (BUMP) slots in built .zdr/.zdd files in-place to matched native normal maps.

Leaves DIFFUSE (all painted street markings and signage), SPECULAR, DETAIL, geometry,
and slot counts completely untouched (0 slot delta).

Usage: ls_upgrade_bumps.py <match.json> <VISE scripts dir> <addon folder> [addon folder ...]
"""
import collections
import glob
import json
import os
import struct
import sys
import time
from concurrent.futures import ProcessPoolExecutor

FLAT_BUMP = (520026030500568887, 2421070583)

UPGRADE_KINDS = {
    "asphalt", "soil", "grass", "sand", "gravel", "concrete", "plaster",
    "oldplaster", "brick", "blocks", "slabs", "tiles", "planks", "ribbed",
    "siding", "shutter",
}


def build_maps(match_path: str):
    m = json.load(open(match_path, encoding="utf-8"))
    by_kind = collections.defaultdict(collections.Counter)
    for t in m["table"]:
        k = t.get("kind", "")
        b = tuple(t["bump"]) if "bump" in t else None
        if not t.get("own") and b and b != FLAT_BUMP and k in UPGRADE_KINDS:
            by_kind[k][b] += 1
    kind_bump = {k: c.most_common(1)[0][0] for k, c in by_kind.items() if c}
    dif_to_bump = {}
    for t in m["table"]:
        k = t.get("kind", "")
        if t.get("own") and k in kind_bump and "dif" in t:
            dif_to_bump[int(t["dif"][0])] = kind_bump[k]
    return dif_to_bump, kind_bump


def _init_worker(vise_scripts: str, dif_to_bump: dict):
    global DW, ZDR, DIF_TO_BUMP, DIFFUSE, BUMP
    repo_tools = os.path.dirname(os.path.abspath(__file__))
    if repo_tools not in sys.path:
        sys.path.insert(0, repo_tools)
    import ls_rage9 as L
    DW, ZDR = L.tools(vise_scripts)
    DIFFUSE, BUMP = L.DIFFUSE, L.BUMP
    DIF_TO_BUMP = dif_to_bump


def _patch_drawable(r, d) -> int:
    sl = r.sp(d.group + 16)
    changed = 0
    for s in range(d.shader_count):
        t = DW.texture_records(r, r.sp(sl + s * 8))
        dif_at = t.get(DIFFUSE)
        bump_at = t.get(BUMP)
        if dif_at is None or bump_at is None:
            continue
        cur_bump_h = struct.unpack_from("<I", r.sys, bump_at - 8)[0]
        cur_bump_k = struct.unpack_from("<Q", r.sys, bump_at + 8)[0]
        if (cur_bump_k, cur_bump_h) != FLAT_BUMP:
            continue
        dif_k = struct.unpack_from("<Q", r.sys, dif_at + 8)[0]
        new_bump = DIF_TO_BUMP.get(dif_k)
        if new_bump is None:
            continue
        new_k, new_h = new_bump
        struct.pack_into("<I", r.sys, bump_at - 8, new_h)
        struct.pack_into("<Q", r.sys, bump_at + 8, new_k)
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
            # Drawable dictionary: count at 0x38 (u16), pointer array at lead(0x30)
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
    dif_to_bump, kind_bump = build_maps(match_path)
    print(f"Loaded {len(dif_to_bump)} upgradeable diffuse->bump mappings across {len(kind_bump)} kinds", flush=True)

    files = []
    for d in dirs:
        files.extend(sorted(glob.glob(os.path.join(d, "*.zdr"))))
        files.extend(sorted(glob.glob(os.path.join(d, "*.zdd"))))
    print(f"Scanning {len(files)} .zdr/.zdd files...", flush=True)

    files_patched = 0
    slots_patched = 0
    errors = []
    with ProcessPoolExecutor(max_workers=8, initializer=_init_worker, initargs=(vise_scripts, dif_to_bump)) as ex:
        for fp, sp, err in ex.map(_patch_file, files, chunksize=32):
            files_patched += fp
            slots_patched += sp
            if err:
                errors.append(err)
    print(f"Upgraded {slots_patched} normal-map slots across {files_patched}/{len(files)} files in {time.time() - t0:.1f}s (errors={len(errors)})", flush=True)
    if errors:
        print("First 5 errors:", errors[:5], flush=True)


if __name__ == "__main__":
    main()

"""Upgrade flat/low-contrast material slots in add-on .zdr/.zdd drawables to high-detail
native RAGE9 material sets (diffuse + matched normal + matte rough specular + detail)
while preserving original tint hues, geometry, collision, and zero slot delta.

Usage:
    python tools/upgrade_leonida_materials.py <vise_scripts_dir> <folder1> [folder2 ...]
"""
from __future__ import annotations

import glob
import os
import struct
import sys
import time
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

BUILDING_SHADER = 0xBCF03FC1
DIFFUSE = 0xC8E8C282
SPECULAR = 0xC6F46E79
BUMP = 0x1E77BF4C
DETAIL = 0x739E3D0D
CONST_AT = 8
CONST_LEN = 240

# Verified matte rough native specular (even, rough, non-metallic)
MATTE_SPEC = (0x0484AE37E87F206E, 4276157906)

# Map low-contrast/flat source diffuse hash ->
# (new_dif, new_bump, new_detail, (tint_r_mul, tint_g_mul, tint_b_mul), bumpiness)
MATERIAL_UPGRADES: dict[int, tuple[tuple[int, int], tuple[int, int], tuple[int, int], tuple[float, float, float], float]] = {
    # Flat asphalt (28, std=4.4) -> 1024px coarse weathered aggregate asphalt (53, std=17.3)
    0x474B15E2FE77397E: (
        (0xB3140CE677FCCF28, 1286475904),
        (0x984614F3CA6C6FD5, 1188501575),
        (0x4701C707038A14E6, 1968187178),
        (0.55, 0.55, 0.55),
        1.45,
    ),
    # Flat asphalt (30, std=3.1) -> 1024x512 native bridge/road tarmac (65, std=25.0)
    0x0EB83EC68BE50155: (
        (0xF25DB61305393A2B, 1477667172),
        (0xFE34FEEC87FAB213, 2891454404),
        (0x59932052CC65CBEE, 2989521796),
        (0.48, 0.48, 0.48),
        1.45,
    ),
    # Blank 512px plaster (147, std=2.6) -> 2048px architectural concrete/stucco (119, std=8.3)
    0x528F1605DE6FE39D: (
        (0x331C52682DA10FFB, 137668816),
        (0xCA7ECF8CC6A6D8DB, 3608813423),
        (0x59932052CC65CBEE, 2989521796),
        (1.0, 1.0, 1.0),
        1.30,
    ),
    # Blank 512px plaster (148, std=1.4) -> 1024px textured concrete/stucco (139, std=16.7)
    0xB0D9714424C8FD13: (
        (0xDBC87813BF2985D3, 2878242949),
        (0x755D7BA1DB4ADA28, 767153863),
        (0x59932052CC65CBEE, 2989521796),
        (1.0, 1.0, 1.0),
        1.30,
    ),
    # Flat plaster (164, std=4.4) -> 1024px rough textured plaster (144, std=9.9)
    0x155D9C78CB73E602: (
        (0xA13FA6986239067D, 888881047),
        (0xD752E0DB3FAA3665, 641886146),
        (0x278DCB9E3A008880, 3147273102),
        (1.0, 1.0, 1.0),
        1.30,
    ),
    # Blank plaster (165, std=1.8) -> 1024x2048 architectural facade stucco (122, std=6.0)
    0xDC37758BBA21F2E0: (
        (0x41B5ED3A263CDC70, 675551773),
        (0x9C9765188C0B4AE2, 1746579689),
        (0x76D39F09DF32FDEE, 3322669958),
        (1.0, 1.0, 1.0),
        1.30,
    ),
    # Blank concrete (130, std=4.1) -> 1024x512 weathered concrete (105, std=19.1)
    0x82F20B80697F7332: (
        (0x2A8B073D1194C2C2, 2825236601),
        (0x3806A8BBA720EAE6, 887280365),
        (0x59932052CC65CBEE, 2989521796),
        (1.0, 1.0, 1.0),
        1.35,
    ),
    # Smooth wood (184, std=7.3) -> 1024px weathered wood planks (200, std=13.7)
    0x84CAE30719DEE5E6: (
        (0x016760F1A1827B8D, 2628442072),
        (0x9D7B5BDABF715314, 1944582635),
        (0x59932052CC65CBEE, 2989521796),
        (0.72, 0.72, 0.72),
        1.35,
    ),
    # Flat olive mesh grass (173, std=5.9) -> 1024px natural soil/foliage (42, std=24.1)
    0x21EE3187ADEBE903: (
        (0x816DBF5DE57113EF, 1934355056),
        (0xD8A23194130CBDF1, 3151105515),
        (0x59932052CC65CBEE, 2989521796),
        (0.75, 0.95, 0.65),
        1.40,
    ),
}


def compute_upgraded_tint(
    orig_rgb: tuple[float, float, float],
    mul_rgb: tuple[float, float, float],
) -> tuple[float, float, float]:
    """Scale linear shader tint while keeping valid [0.02, 1.0] PBR range."""
    return tuple(
        max(0.02, min(1.0, float(orig_rgb[i]) * float(mul_rgb[i])))
        for i in range(3)
    )


def _init_worker(vise_scripts: str) -> None:
    global DW, ZDR
    import ls_rage9 as L
    DW, ZDR = L.tools(vise_scripts)


def _patch_drawable(r, d) -> int:
    changed = 0
    sl = r.sp(d.group + 16)
    for i, sname in enumerate(d.shader_names):
        if sname != BUILDING_SHADER:
            continue
        at = r.sp(sl + i * 8)
        if int(r.sys[at + 0x39]) != 0:  # opaque only
            continue
        t = DW.texture_records(r, at)
        if t.get(DIFFUSE) is None:
            continue
        dif_h = ZDR.u64(r.sys, t[DIFFUSE] + 8)
        spec_entry = MATERIAL_UPGRADES.get(dif_h)
        if spec_entry is None:
            continue
        new_dif, new_bump, new_det, tint_mul, bumpiness = spec_entry

        # Rebind diffuse, specular, bump, and detail texture descriptors
        struct.pack_into("<Q", r.sys, t[DIFFUSE] + 8, new_dif[0])
        struct.pack_into("<I", r.sys, t[DIFFUSE] - 8, new_dif[1])
        if t.get(SPECULAR) is not None:
            struct.pack_into("<Q", r.sys, t[SPECULAR] + 8, MATTE_SPEC[0])
            struct.pack_into("<I", r.sys, t[SPECULAR] - 8, MATTE_SPEC[1])
        if t.get(BUMP) is not None:
            struct.pack_into("<Q", r.sys, t[BUMP] + 8, new_bump[0])
            struct.pack_into("<I", r.sys, t[BUMP] - 8, new_bump[1])
        if t.get(DETAIL) is not None:
            struct.pack_into("<Q", r.sys, t[DETAIL] + 8, new_det[0])
            struct.pack_into("<I", r.sys, t[DETAIL] - 8, new_det[1])

        # Update shader constants: bumpiness (3), micro-detail (44..47), and tint (40..42)
        c_off = r.sp(at + 8) + CONST_AT
        if c_off + CONST_LEN <= len(r.sys):
            consts = list(struct.unpack_from("<60f", r.sys, c_off))
            consts[3] = max(consts[3], bumpiness)
            consts[44] = max(consts[44], 0.70)
            consts[45] = max(consts[45], 0.90)
            consts[46] = max(consts[46], 20.0)
            consts[47] = max(consts[47], 20.0)
            if tint_mul != (1.0, 1.0, 1.0):
                tr, tg, tb = compute_upgraded_tint((consts[40], consts[41], consts[42]), tint_mul)
                consts[40], consts[41], consts[42] = tr, tg, tb
            struct.pack_into("<60f", r.sys, c_off, *consts)
        changed += 1
    return changed


def _process_file(path: str) -> tuple[int, int]:
    try:
        raw = open(path, "rb").read()
        if len(raw) < 32 or raw[:4] != b"RSC8":
            return 0, 0
        sys_size = struct.unpack_from("<I", raw, 8)[0] & 0x7FFFFFF0
        sys_buf = bytearray(raw[16 : 16 + sys_size])
        r = ZDR.Resource(bytes(raw[:16]) + bytes(sys_buf), sys_size)
        r.sys = sys_buf
        changed = 0
        if path.lower().endswith(".zdd"):
            cnt = struct.unpack_from("<H", r.sys, 0x38)[0]
            arr = r.sp(0x30)
            for idx in range(cnt):
                dp = r.sp(arr + idx * 8)
                if dp:
                    changed += _patch_drawable(r, ZDR.Drawable(r, dp))
        else:
            changed += _patch_drawable(r, ZDR.Drawable(r))
        if changed > 0:
            out = raw[:16] + bytes(r.sys) + raw[16 + sys_size :]
            tmp = path + ".tmp"
            with open(tmp, "wb") as f:
                f.write(out)
            os.replace(tmp, path)
            return 1, changed
        return 0, 0
    except Exception:
        return 0, 0


def main() -> int:
    if len(sys.argv) < 3:
        print("Usage: upgrade_leonida_materials.py <vise_scripts> <dir1> [dir2 ...]")
        return 2
    vise_scripts = sys.argv[1]
    files: list[str] = []
    for d in sys.argv[2:]:
        files.extend(glob.glob(os.path.join(d, "*.zdr")))
        files.extend(glob.glob(os.path.join(d, "*.zdd")))
    files.sort()
    t0 = time.time()
    n_files = 0
    n_slots = 0
    with ProcessPoolExecutor(8, initializer=_init_worker, initargs=(vise_scripts,)) as ex:
        for f_mod, s_mod in ex.map(_process_file, files, chunksize=32):
            n_files += f_mod
            n_slots += s_mod
    print(f"Upgraded {n_slots} flat material slots across {n_files}/{len(files)} files in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

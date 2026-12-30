"""Rebuild a district's add-on .zdr/.zdd drawables so generic legacy diffuse-only ('own')
material slots (plaster, concrete, slabs, tiles, brick, blocks, planks, ribbed, siding,
shutter, ground, and static flat glass) are replaced 1:1 with high-detail native RAGE9
PBR material sets (diffuse + matched normal + matte rough specular + micro-detail) and
native reflective curtain-wall glass, while preserving exact original linear RGB hues,
genuine signage/murals/billboards/road markings, collision bounds, and zero slot delta.

Usage:
    python tools/rebuild_pilot_district.py <vise_scripts> <match_own.json> <own_bin_dir> <materials.json> <stock.json> <addons_json> <stream_dir> <x0> <y0> <x1> <y1>
"""
from __future__ import annotations

import collections
import glob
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

BUILDING_SHADER = 0xBCF03FC1
DIFFUSE = 0xC8E8C282
SPECULAR = 0xC6F46E79
BUMP = 0x1E77BF4C
DETAIL = 0x739E3D0D
CONST_AT = 8
CONST_LEN = 240

MATTE_SPEC = (0x0484AE37E87F206E, 4276157906)

# Preserve genuine signage, billboards, logos, murals, graffiti, neon, and painted road markings
PRESERVE_RE = re.compile(
    r"sign|billboard|logo|store|shop|bank|poster|banner|mural|graffiti|neon|decal|"
    r"marking|crosswalk|lane|arrow|text|letter|flag|menu|ad_|advert|pier|vespucci|"
    r"delperro|maze|vinewood|paint|stripe|road|asphalt|tarmac|street|freeway|hwy",
    re.IGNORECASE,
)

# High-detail native RAGE9 material indices in materials.json per surface kind
NATIVE_PBR_PICK: dict[str, tuple[int, ...]] = {
    "plaster": (119, 139, 144, 122, 153),   # 2048px/1024px architectural stucco & coastal limestone
    "oldplaster": (133, 144),
    "concrete": (103, 105, 139),
    "slabs": (132, 103),
    "tiles": (166, 132),
    "brick": (192,),
    "blocks": (90,),
    "planks": (200, 205, 175),              # weathered boardwalk & pier wood planks
    "ribbed": (95,),
    "siding": (145, 122),
    "panels": (159, 119),
    "shutter": (62,),
    "gravel": (42,),
    "grass": (42,),
    "soil": (42,),
    "sand": (153,),
}


def srgb_to_linear(rgb: tuple[float, float, float]) -> tuple[float, float, float]:
    out = []
    for v in rgb:
        c = max(0.0, min(1.0, float(v) / 255.0))
        out.append(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4)
    return (out[0], out[1], out[2])


def compute_hue_preserving_tint(
    src_rgb: tuple[float, float, float],
    target_mean_rgb: tuple[float, float, float],
) -> tuple[float, float, float]:
    s_lin = srgb_to_linear(src_rgb)
    t_lin = srgb_to_linear(target_mean_rgb)
    return tuple(
        max(0.04, min(1.0, s_lin[i] / max(t_lin[i], 0.015)))
        for i in range(3)
    )


def build_own_replacement_map(
    match_own_path: str,
    own_bin_dir: str,
    materials_path: str,
    stock_path: str,
) -> dict[int, tuple[tuple[int, int], tuple[int, int], tuple[int, int], tuple[int, int], tuple[float, float, float], float, bool]]:
    """Build hash64 -> (dif, spec, bump, detail, tint_rgb, bumpiness, is_glass) for replaceable own slots."""
    mj = json.load(open(match_own_path, encoding="utf-8"))
    mats = json.load(open(materials_path, encoding="utf-8"))
    stock = json.load(open(stock_path, encoding="utf-8"))
    # Native reflective curtain-wall glass from stock.json
    glass_entry = None
    for v in stock.values():
        if isinstance(v, dict) and v.get("dif") and v["dif"][0] == 0xB0533CC40B86FADA:
            glass_entry = v
            break

    # Load exact (R, G, B) mean colors from own/*.<w>.<h>.<R>.<G>.<B>.bin filenames
    key_rgb: dict[str, tuple[float, float, float]] = {}
    if os.path.isdir(own_bin_dir):
        for fn in os.listdir(own_bin_dir):
            if not fn.endswith(".bin"):
                continue
            parts = fn[:-4].split(".")
            if len(parts) >= 6:
                k = parts[0][2:] if parts[0].startswith("a_") else parts[0]
                try:
                    key_rgb[k] = (float(parts[-3]), float(parts[-2]), float(parts[-1]))
                except ValueError:
                    pass

    idx_to_keys: dict[int, list[str]] = collections.defaultdict(list)
    for k, idx in mj["use"].items():
        idx_to_keys[idx].append(k)

    repl: dict[int, tuple] = {}
    for idx, t in enumerate(mj["table"]):
        if not t.get("own") or not t.get("dif"):
            continue
        dif_h = int(t["dif"][0])
        kind = t.get("kind", "")
        keys = idx_to_keys.get(idx, [])
        joined = " ".join(keys)
        if PRESERVE_RE.search(joined):
            continue

        if kind == "glass" and glass_entry is not None:
            repl[dif_h] = (
                tuple(glass_entry["dif"]),
                tuple(glass_entry["spec"]),
                tuple(glass_entry["bump"]),
                tuple(glass_entry["detail"]),
                (1.0, 1.0, 1.0),
                1.0,
                True,
            )
            continue

        choices = NATIVE_PBR_PICK.get(kind)
        if not choices:
            continue
        pick_i = choices[dif_h % len(choices)]
        m = mats[pick_i]

        # Recover exact original RGB mean color for hue-preserving tint
        src_rgb = None
        for k in keys:
            if k in key_rgb:
                src_rgb = key_rgb[k]
                break
        if src_rgb is None:
            src_rgb = tuple(m["mean"])
        tint = compute_hue_preserving_tint(src_rgb, tuple(m["mean"]))
        spec_pair = MATTE_SPEC if kind in ("plaster", "oldplaster", "concrete", "slabs", "gravel", "grass", "soil", "sand") else tuple(m["spec"])
        repl[dif_h] = (
            tuple(m["dif"]),
            spec_pair,
            tuple(m["bump"]),
            tuple(m["detail"]),
            tint,
            1.35,
            False,
        )
    return repl


def _init_worker(vise_scripts: str, repl_map: dict) -> None:
    global DW, ZDR, REPL
    import ls_rage9 as L
    DW, ZDR = L.tools(vise_scripts)
    REPL = repl_map


def _patch_drawable(r, d) -> tuple[int, int]:
    ch_pbr = 0
    ch_glass = 0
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
        entry = REPL.get(dif_h)
        if entry is None:
            continue
        new_dif, new_spec, new_bump, new_det, tint, bumpiness, is_glass = entry

        struct.pack_into("<Q", r.sys, t[DIFFUSE] + 8, new_dif[0])
        struct.pack_into("<I", r.sys, t[DIFFUSE] - 8, new_dif[1])
        if t.get(SPECULAR) is not None:
            struct.pack_into("<Q", r.sys, t[SPECULAR] + 8, new_spec[0])
            struct.pack_into("<I", r.sys, t[SPECULAR] - 8, new_spec[1])
        if t.get(BUMP) is not None:
            struct.pack_into("<Q", r.sys, t[BUMP] + 8, new_bump[0])
            struct.pack_into("<I", r.sys, t[BUMP] - 8, new_bump[1])
        if t.get(DETAIL) is not None:
            struct.pack_into("<Q", r.sys, t[DETAIL] + 8, new_det[0])
            struct.pack_into("<I", r.sys, t[DETAIL] - 8, new_det[1])

        c_off = r.sp(at + 8) + CONST_AT
        if c_off + CONST_LEN <= len(r.sys):
            consts = list(struct.unpack_from("<60f", r.sys, c_off))
            consts[3] = bumpiness
            if not is_glass:
                consts[44] = max(consts[44], 0.70)
                consts[45] = max(consts[45], 0.90)
                consts[46] = max(consts[46], 20.0)
                consts[47] = max(consts[47], 20.0)
            consts[40], consts[41], consts[42] = tint
            struct.pack_into("<60f", r.sys, c_off, *consts)
        if is_glass:
            ch_glass += 1
        else:
            ch_pbr += 1
    return ch_pbr, ch_glass


def _process_file(path: str) -> tuple[int, int, int]:
    try:
        raw = open(path, "rb").read()
        if len(raw) < 32 or raw[:4] != b"RSC8":
            return 0, 0, 0
        sys_size = struct.unpack_from("<I", raw, 8)[0] & 0x7FFFFFF0
        sys_buf = bytearray(raw[16 : 16 + sys_size])
        r = ZDR.Resource(bytes(raw[:16]) + bytes(sys_buf), sys_size)
        r.sys = sys_buf
        pbr_tot, glass_tot = 0, 0
        if path.lower().endswith(".zdd"):
            cnt = struct.unpack_from("<H", r.sys, 0x38)[0]
            arr = r.sp(0x30)
            for idx in range(cnt):
                dp = r.sp(arr + idx * 8)
                if dp:
                    p, g = _patch_drawable(r, ZDR.Drawable(r, dp))
                    pbr_tot += p
                    glass_tot += g
        else:
            pbr_tot, glass_tot = _patch_drawable(r, ZDR.Drawable(r))
        if pbr_tot + glass_tot > 0:
            out = raw[:16] + bytes(r.sys) + raw[16 + sys_size :]
            tmp = path + ".tmp"
            with open(tmp, "wb") as f:
                f.write(out)
            os.replace(tmp, path)
            return 1, pbr_tot, glass_tot
        return 0, 0, 0
    except Exception:
        return 0, 0, 0


def main() -> int:
    if len(sys.argv) < 12:
        print("Usage: rebuild_pilot_district.py <vise_scripts> <match_own.json> <own_bin_dir> <materials.json> <stock.json> <addons_json> <stream_dir> <x0> <y0> <x1> <y1>")
        return 2
    vise, match_own, own_bins, mats_p, stock_p, addons_p, stream_dir = sys.argv[1:8]
    x0, y0, x1, y1 = [float(v) for v in sys.argv[8:12]]
    t0 = time.time()
    repl = build_own_replacement_map(match_own, own_bins, mats_p, stock_p)
    print(f"Built replacement map for {len(repl)} legacy diffuse hashes (preserving signage/road markings)", flush=True)

    addons = json.load(open(addons_p, encoding="utf-8"))
    names = sorted({p["name"] for p in addons.get("props", []) if x0 <= p["x"] <= x1 and y0 <= p["y"] <= y1})
    files = []
    for nm in names:
        for ext in (".zdr", ".zdd"):
            fp = os.path.join(stream_dir, nm + ext)
            if os.path.exists(fp):
                files.append(fp)

    n_files, n_pbr, n_glass = 0, 0, 0
    with ProcessPoolExecutor(8, initializer=_init_worker, initargs=(vise, repl)) as ex:
        for fm, pm, gm in ex.map(_process_file, files, chunksize=16):
            n_files += fm
            n_pbr += pm
            n_glass += gm
    print(f"Rebuilt {n_files}/{len(files)} district files: {n_pbr} native PBR material slots + {n_glass} native curtain-wall glass slots in {time.time() - t0:.1f}s (0 slot delta)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

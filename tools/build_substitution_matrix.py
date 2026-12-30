"""Build a deterministic JSON and CSV substitution matrix mapping the top 200 most-used
source map archetypes to verified native base-title architectural, prop, and foliage archetypes.

Usage:
    python tools/build_substitution_matrix.py <ls_inputs_dir> <native_veg_csv> <native_arch_catalog_json> <out_prefix>
"""
from __future__ import annotations

import collections
import csv
import glob
import json
import os
import re
import sys


def joaat(name: str) -> int:
    h = 0
    for c in name.lower().encode("utf-8"):
        h = (h + c) & 0xFFFFFFFF
        h = (h + ((h << 10) & 0xFFFFFFFF)) & 0xFFFFFFFF
        h = (h ^ (h >> 6)) & 0xFFFFFFFF
    h = (h + ((h << 3) & 0xFFFFFFFF)) & 0xFFFFFFFF
    h = (h ^ (h >> 11)) & 0xFFFFFFFF
    h = (h + ((h << 15) & 0xFFFFFFFF)) & 0xFFFFFFFF
    return h


# Rule table: (regex, category, substitution_mode, target_native_name, native_library, notes)
RULES: list[tuple[str, str, str, str, str, str]] = [
    # Underwater / coastal flora
    (r"coral|seaweed|kelp", "coastal_foliage", "direct_native_swap", "veg_bush_sea_lavander_med_01", "generic_bushes", "Coastal shoreline foliage"),
    # Hedges / urban greenery
    (r"hedgetallmed|hedgetall", "urban_hedge", "direct_native_swap", "veg_bush_topiary_lrg_01", "garden", "Tall manicured urban hedge"),
    (r"hedgetallsml|sml_opt_hdge|hedge", "urban_hedge", "direct_native_swap", "veg_bush_neat_med_01", "garden", "Trimmed coastal/urban hedge"),
    (r"weed|grass|bush|shrub", "foliage_groundcover", "direct_native_swap", "veg_bush_low_med_01", "generic_bushes", "Wind-animated native ground cover"),
    (r"palm", "foliage_palm", "direct_native_swap", "veg_tree_palm_royal_lrg_01", "trees", "Native royal/fan palm with wind shader"),
    # Lighting / emissives
    (r"flurlight|light_master|lights|lamp|streetlight", "street_lighting", "direct_native_swap", "ap_04_walkway_00", "ap_lighting_kit", "Dynamic native volumetric/emissive lighting fixture"),
    # Bridge / highway / road railings & barriers
    (r"br_rail|railing|rail|fnc|fence|gate|barrier|h_bar", "fencing_railing", "direct_native_swap", "bk_01_base_01_railing_a", "bk_urban_kit", "Native architectural railing / barrier"),
    # Port / industrial / dock / marine hardware
    (r"jetty|pier|dockdetail|seawall|swl", "pier_boardwalk", "modular_kit_rebuild", "bk_road_bridge_01_fenders", "po_marine_kit", "Native weathered timber/concrete dock & seawall"),
    (r"buffer|tyremaster|lifebelt|ladder|lad_main|valve|pipes|tank|crane|container", "industrial_port", "modular_kit_rebuild", "id_09b_warehouse_dock", "id_industrial_kit", "Native industrial port hardware & dock detail"),
    # Interior / office / street furniture
    (r"deskset|bucketseat|pot|box_0|crate|bench|bin", "urban_prop", "direct_native_swap", "ap_02_hangar_03_details", "ap_prop_kit", "Native high-res PBR urban/commercial prop"),
    # Architectural structural details (pillars, arches, balconies, beams)
    (r"curvebal|balc", "coastal_commercial", "modular_kit_rebuild", "sb_06_hotel_01", "sb_beach_kit", "Native coastal Art Deco balcony & trim"),
    (r"pillar|arch|beams", "residential_villa", "modular_kit_rebuild", "sb_17_hotel_02", "sb_villa_kit", "Native limestone/stucco structural colonnade"),
    # District-based fallback architecture
    (r"^vb_|^sm_", "coastal_commercial", "modular_kit_rebuild", "sb_24_build1", "sb_beach_kit", "Native coastal Art Deco & boardwalk commercial kit"),
    (r"^bh1_|^ch1_|^ch2_|^ch3_|^bt1_", "residential_villa", "modular_kit_rebuild", "sb_07_apt2", "sb_villa_kit", "Native hillside luxury stucco & glass villa kit"),
    (r"^dt1_|^kt1_", "downtown_highrise", "modular_kit_rebuild", "bk_04_building_01_roof_02", "bk_highrise_kit", "Native curtain-wall high-rise & parallax interior kit"),
    (r"^po1_|^id1_|^id2_|^sp1_", "industrial_port", "modular_kit_rebuild", "id_08b_warehouse_02", "id_industrial_kit", "Native industrial warehouse & port crane kit"),
    (r"^ap1_", "airport_infra", "modular_kit_rebuild", "ap_02_hangar_03", "ap_airport_kit", "Native airport terminal & hangar kit"),
    (r"^sc1_|^ss1_|^hw1_", "urban_commercial", "modular_kit_rebuild", "sb_04_newshops_b", "sb_commercial_kit", "Native urban commercial strip & stucco kit"),
]


def classify_archetype(name: str, top_region: str) -> tuple[str, str, str, str, str]:
    low = name.lower()
    for pat, cat, mode, target, lib, note in RULES:
        if re.search(pat, low):
            return cat, mode, target, lib, note
    # Region-based default
    if top_region in ("venice", "santamon"):
        return "coastal_commercial", "modular_kit_rebuild", "sb_24_build1", "sb_beach_kit", "Coastal commercial kit"
    if top_region in ("downtown", "koreatown"):
        return "downtown_highrise", "modular_kit_rebuild", "bk_02_condo_02", "bk_highrise_kit", "Downtown high-rise kit"
    if top_region in ("beverly", "sunset", "hollywood"):
        return "residential_villa", "modular_kit_rebuild", "sb_17_hotel_02", "sb_villa_kit", "Hillside luxury stucco kit"
    if top_region in ("port", "indust1", "indust2", "sanpedro"):
        return "industrial_port", "modular_kit_rebuild", "id_08b_warehouse_02", "id_industrial_kit", "Industrial/port kit"
    return "urban_commercial", "modular_kit_rebuild", "sb_04_newshops_b", "sb_commercial_kit", "General native urban kit"


def build_matrix(
    ls_inputs_dir: str,
    native_veg_csv: str,
    native_arch_json: str,
    top_n: int = 200,
) -> list[dict]:
    # Load verified native sets
    veg_hashes: dict[str, str] = {}
    if os.path.exists(native_veg_csv):
        with open(native_veg_csv, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                veg_hashes[row["name"].lower()] = row["hash32"]

    arch_set: set[str] = set()
    if os.path.exists(native_arch_json):
        for row in json.load(open(native_arch_json, encoding="utf-8")):
            for m in row.get("models", []):
                arch_set.add(m.lower())

    counts: collections.Counter[str] = collections.Counter()
    regions: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    for fp in sorted(glob.glob(os.path.join(ls_inputs_dir, "blocks_*.json"))):
        reg = os.path.basename(fp)[7:-5]
        data = json.load(open(fp, encoding="utf-8"))
        for _blk, entries in data.items():
            for arch, _unk, placements in entries:
                n = len(placements)
                counts[arch] += n
                regions[arch][reg] += n

    rows: list[dict] = []
    for rank, (arch, cnt) in enumerate(counts.most_common(top_n), start=1):
        top_reg = regions[arch].most_common(1)[0][0]
        cat, mode, target, lib, note = classify_archetype(arch, top_reg)
        t_low = target.lower()
        t_hash = veg_hashes.get(t_low, f"0x{joaat(target):08X}")
        verified = (t_low in veg_hashes) or (t_low in arch_set)
        rows.append({
            "rank": rank,
            "source_archetype": arch,
            "source_hash32": f"0x{joaat(arch):08X}",
            "placement_count": cnt,
            "primary_district": top_reg,
            "category": cat,
            "substitution_mode": mode,
            "target_native_archetype": target,
            "target_native_hash32": t_hash,
            "native_library": lib,
            "verified_in_native_catalog": verified,
            "notes": note,
        })
    return rows


def main() -> int:
    if len(sys.argv) < 5:
        print("Usage: build_substitution_matrix.py <ls_inputs_dir> <veg_csv> <arch_json> <out_prefix>")
        return 2
    rows = build_matrix(sys.argv[1], sys.argv[2], sys.argv[3], top_n=200)
    out_prefix = sys.argv[4]
    os.makedirs(os.path.dirname(os.path.abspath(out_prefix)), exist_ok=True)
    with open(out_prefix + ".json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    with open(out_prefix + ".csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    verified_n = sum(1 for r in rows if r["verified_in_native_catalog"])
    cats = collections.Counter(r["category"] for r in rows)
    print(f"Wrote {len(rows)} rows ({verified_n}/{len(rows)} verified in native catalog) -> {out_prefix}.json/.csv")
    print("Categories:", dict(cats.most_common()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Build helpers for the tropical island addition for the online mode of this game's predecessor.

Provides:
- Placement & minimap grid bounds southeast of the southern keys inside the active 24x21 minimap grid
  (zero overlap with base-title land, items, or mission objectives).
- Material-table merger (`merge_material_tables`) that combines already-packed custom diffuse textures
  with color-matched native PBR materials while fixing coastal rock/boulder materials.
- Native tropical foliage palettes (coconut palms, banana trees, areca clusters, banyans, mangroves,
  tropical ferns, bird-of-paradise, bougainvillea, and tropical lush grass) using zero extra drawable slots.
"""
import json
import re
from pathlib import Path

# Default shift from predecessor coordinates (~4700, -5200) into open ocean southeast of the southern keys
# at (+2200, -6800), well inside the active 24x21 minimap grid (rows s06..s08, cols e01..e04).
DEFAULT_OFFSET = (-2500.0, -1600.0, 0.0)
MINIMAP_GRID_BOUNDS = (0, 5, -8, -4)  # (X0, X1, Y0, Y1) in 1024 m minimap squares
CALM_WATER_BOUNDS = (400.0, 4200.0, -8500.0, -5000.0)  # (min_x, max_x, min_y, max_y)

ROCK_RE = re.compile(r"rock|boulder|cliff|stone|coral|reef|pebble", re.IGNORECASE)

BEACH_PALMS = (
    "veg_tree_palm_coconut_bend_lrg_01",
    "veg_tree_palm_coconut_lrg_01",
    "veg_tree_palm_coconut_med_02",
    "veg_tree_palm_coconut_med_03",
    "veg_tree_palm_coconut_med_04",
    "veg_tree_palm_coconut_med_05",
)

JUNGLE_CANOPY = (
    "veg_tree_palm_coconut_lrg_01",
    "veg_tree_palm_coconut_med_02",
    "veg_tree_palm_coconut_med_03",
    "veg_tree_palm_coconut_sml_04",
    "veg_tree_palm_coconut_sml_06",
    "veg_tree_banyan_lrg_01",
    "veg_tree_banyan_med_01",
    "veg_tree_banyan_sml_01",
    "veg_tree_banana_lrg_01",
    "veg_tree_banana_med_02",
    "veg_tree_palm_areca_grp_lrg_01",
    "veg_tree_palm_areca_grp_sml_01",
    "veg_tree_palm_areca_grp_sml_02",
)

COVE_MANGROVES = (
    "veg_tree_red_mangrove_lrg_01",
    "veg_tree_black_mangrove_med_01",
    "veg_tree_button_mangrove_med_01",
)

JUNGLE_SHRUBS = (
    "veg_bush_fern_low_01",
    "veg_bush_fern_med_01",
    "veg_bush_fern_med_02",
    "veg_bush_fern_med_03",
    "veg_bush_fern_med_04",
    "veg_bush_fern_nest_lrg_01",
    "veg_bush_agave_med_01",
    "veg_bush_aloe_med_01",
    "veg_bush_birdofparadise_med_01",
    "veg_bush_bougainvillea_lrg_01",
)

TROPICAL_GRASS = (
    "veg_grass_tropical_lush_01",
    "veg_grass_tropical_lush_tall_01",
    "veg_grass_tropical_lush_tall_02",
    "veg_grass_sawgrass_lush_01",
    "veg_grass_sawgrass_lush_02",
    "veg_grass_sawgrass_lush_03",
)


def merge_material_tables(base_match: dict, island_match: dict) -> tuple[dict, dict]:
    """Merge already-packed custom diffuse textures from `base_match` with unique
    color-matched native PBR materials from `island_match`, fixing coastal rocks."""
    table = list(base_match["table"])
    use = {}
    sheets = set(base_match.get("sheets", []))
    soft = set(base_match.get("soft", []))
    files = dict(base_match.get("files", {}))
    twin = dict(base_match.get("twin", {}))

    rock_proto = None
    for t in island_match["table"]:
        if t.get("kind") in ("gravel", "concrete") and not t.get("own"):
            rock_proto = dict(t)
            rock_proto["kind"] = "gravel"
            rock_proto["tint"] = [0.42, 0.39, 0.35]
            break

    island_idx_map = {}
    stats = {"reused_packed": 0, "native_pbr": 0, "rocks_fixed": 0}

    for k, isl_i in island_match["use"].items():
        if isl_i < 0:
            use[k] = -1
            continue
        base_i = base_match["use"].get(k, -1)
        if base_i >= 0:
            use[k] = base_i
            if base_match["table"][base_i].get("own"):
                stats["reused_packed"] += 1
            continue

        entry = dict(island_match["table"][isl_i])
        if ROCK_RE.search(k) and entry.get("kind") == "plaster" and rock_proto is not None:
            new_i = len(table)
            table.append(dict(rock_proto))
            use[k] = new_i
            stats["rocks_fixed"] += 1
            stats["native_pbr"] += 1
            continue

        if isl_i not in island_idx_map:
            island_idx_map[isl_i] = len(table)
            table.append(entry)
        use[k] = island_idx_map[isl_i]
        stats["native_pbr"] += 1

    for k in island_match.get("sheets", []):
        if k not in base_match["use"]:
            sheets.add(k)
    for k, v in island_match.get("files", {}).items():
        if k not in files:
            files[k] = v

    merged = {
        "rooms": False,
        "table": table,
        "use": use,
        "sheets": sorted(sheets),
        "soft": sorted(soft),
        "files": files,
        "twin": twin,
        "white": base_match.get("white", island_match.get("white")),
    }
    return merged, stats


def merge_material_files(base_path: str | Path, island_path: str | Path, out_path: str | Path) -> dict:
    base_match = json.loads(Path(base_path).read_text(encoding="utf-8"))
    island_match = json.loads(Path(island_path).read_text(encoding="utf-8"))
    merged, stats = merge_material_tables(base_match, island_match)
    Path(out_path).write_text(json.dumps(merged), encoding="utf-8")
    return stats

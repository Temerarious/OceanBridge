"""Unit tests for OceanBridge End-User Builder (OB-01..OB-06, manifest, warnings)."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "builder"))
import oceanbridge_builder as ob


def make_fake_base(root: Path, exe_size: int = 4096, with_data: bool = True) -> Path:
    d = root / "newer_title"
    d.mkdir(parents=True, exist_ok=True)
    (d / "game_scarlett_master.exe").write_bytes(b"X" * exe_size)
    if with_data:
        (d / "data").mkdir(exist_ok=True)
    return d


def make_fake_older(root: Path, rpf_size: int = 4096) -> Path:
    d = root / "older_title"
    d.mkdir(parents=True, exist_ok=True)
    (d / "x64a.rpf").write_bytes(b"R" * rpf_size)
    (d / "common.rpf").write_bytes(b"C" * rpf_size)
    return d


class BuilderTests(unittest.TestCase):
    def test_ob01_missing_base_title(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ob.BuilderError) as ctx:
                ob.validate_base_title(Path(td) / "missing")
            self.assertEqual(ctx.exception.code, "OB-01")

    def test_ob02_missing_older_title(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ob.BuilderError) as ctx:
                ob.validate_older_title(Path(td) / "missing")
            self.assertEqual(ctx.exception.code, "OB-02")

    def test_ob03_unsupported_base_layout(self):
        with tempfile.TemporaryDirectory() as td:
            base = make_fake_base(Path(td), with_data=False)
            with self.assertRaises(ob.BuilderError) as ctx:
                ob.validate_base_title(base)
            self.assertEqual(ctx.exception.code, "OB-03")

    def test_ob04_disk_space_check(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ob.BuilderError) as ctx:
                ob.check_disk_space(Path(td), min_free_gb=9999999.0)
            self.assertEqual(ctx.exception.code, "OB-04")

    def test_ob05_damaged_archive(self):
        with tempfile.TemporaryDirectory() as td:
            older = make_fake_older(Path(td), rpf_size=12)
            with self.assertRaises(ob.BuilderError) as ctx:
                ob.validate_older_title(older)
            self.assertEqual(ctx.exception.code, "OB-05")

    def test_ob06_failed_tool_step(self):
        with self.assertRaises(ob.BuilderError) as ctx:
            ob.run_tool_step(
                [sys.executable, "-c", "import sys; sys.exit(2)"],
                REPO_ROOT,
                "Failing step",
                dry_run=False,
                report=lambda *_: None,
            )
        self.assertEqual(ctx.exception.code, "OB-06")

    def test_dry_run_and_manifest_up_to_date(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base = make_fake_base(root)
            older = make_fake_older(root)
            mod_root = root / "mod_root"
            mod_root.mkdir()

            events = []
            cfg = ob.BuildConfig(
                base_dir=base,
                older_dir=older,
                mod_root=mod_root,
                repo_root=REPO_ROOT,
                min_free_gb=0.01,
                dry_run=True,
            )
            res = ob.run_builder(cfg, on_progress=lambda p, t, e: events.append((p, t, e)))
            self.assertEqual(res["status"], "dry_run_ok")
            self.assertTrue(events and events[-1][0] == 100.0)

            # Simulate installed add-on, base-map override, vegetation, and inland water outputs
            for sub in [
                "mods/stream/lsopening",
                "mods/stream/lsmap",
                "mods/stream/addon/lsbridge",
                "mods/stream/addon/lsland",
                "mods/stream/addon/lsrest",
                "mods/stream/addon/lsmap",
                "mods/stream/addon/lsplants",
                "plugins/ocean-bridge/addons",
                "plugins/ocean-bridge/addons/plants",
            ]:
                d = mod_root / sub
                d.mkdir(parents=True, exist_ok=True)
                (d / "marker.bin").write_bytes(b"ok")
            water_zmt = mod_root / "mods/platform/levels/americas/water.zmt"
            water_zmt.parent.mkdir(parents=True, exist_ok=True)
            water_zmt.write_bytes(b"PSIN")
            ob.write_manifest(mod_root, res["base_fingerprint"], res["older_fingerprint"])
            self.assertTrue(ob.is_install_up_to_date(mod_root, res["base_fingerprint"], res["older_fingerprint"]))
            # Removing base-map collision opening or water.zmt must invalidate up_to_date
            (mod_root / "mods/stream/lsopening/marker.bin").unlink()
            self.assertFalse(ob.is_install_up_to_date(mod_root, res["base_fingerprint"], res["older_fingerprint"]))
            (mod_root / "mods/stream/lsopening/marker.bin").write_bytes(b"ok")
            water_zmt.unlink()
            self.assertFalse(ob.is_install_up_to_date(mod_root, res["base_fingerprint"], res["older_fingerprint"]))
            water_zmt.write_bytes(b"PSIN")
            self.assertTrue(ob.is_install_up_to_date(mod_root, res["base_fingerprint"], res["older_fingerprint"]))

            res2 = ob.run_builder(cfg)
            self.assertEqual(res2["status"], "up_to_date")

    def test_late_replacements_warning(self):
        with tempfile.TemporaryDirectory() as td:
            mod_root = Path(td)
            (mod_root / "vise.log").write_text(
                "[INFO] [vise-vfs] stream sync: bound=0 addons=7447 late_replacements=34 failures=0\n",
                encoding="utf-8",
            )
            warn = ob.check_late_replacements_warning(mod_root)
            self.assertIsNotNone(warn)
            self.assertIn("late_replacements=34", warn)

            (mod_root / "vise.log").write_text(
                "[INFO] [vise-vfs] stream sync: bound=0 addons=7447 late_replacements=0 failures=0\n",
                encoding="utf-8",
            )
            self.assertIsNone(ob.check_late_replacements_warning(mod_root))

    def test_format_eta(self):
        self.assertEqual(ob.format_eta(45), "45s left")
        self.assertEqual(ob.format_eta(125), "2m 05s left")
        self.assertEqual(ob.format_eta(3665), "1h 01m left")

    def test_high_detail_road_mud_and_signage_rules(self):
        sys.path.insert(0, str(REPO_ROOT / "tools"))
        import ls_own

        for sample in ("road_asphalt_markings", "country_mud_01", "bank_sign_front", "dirt_track_a"):
            self.assertIsNotNone(ls_own.HIGH_DETAIL_RE.search(sample), sample)
        for kind in ("road", "mud", "dirt", "concrete", "brick", "stone"):
            self.assertIn(kind, ls_own.KEEP_BUMP_KINDS)

    def test_tropical_island_config_and_merge(self):
        sys.path.insert(0, str(REPO_ROOT / "tools"))
        import tropical_island as ti

        # Must sit inside the active 24x21 minimap grid (s05..s08, e01..e05)
        x0, x1, y0, y1 = ti.MINIMAP_GRID_BOUNDS
        self.assertGreaterEqual(x0, 0)
        self.assertGreaterEqual(y0, -8)
        self.assertLessEqual(y1, -4)

        base = {
            "table": [{"kind": "brick", "own": True, "dif": [1, 2]}],
            "use": {"villa_brick": 0},
        }
        island = {
            "table": [
                {"kind": "plaster", "own": False, "dif": [3, 4], "tint": [1.0, 1.0, 1.0]},
                {"kind": "gravel", "own": False, "dif": [5, 6], "tint": [0.5, 0.5, 0.5]},
            ],
            "use": {"villa_brick": 0, "coastal_boulder_01": 0, "unique_wall": 0},
        }
        merged, stats = ti.merge_material_tables(base, island)
        self.assertEqual(stats["reused_packed"], 1)
        self.assertEqual(stats["rocks_fixed"], 1)
        self.assertEqual(stats["native_pbr"], 2)
        self.assertEqual(merged["table"][merged["use"]["coastal_boulder_01"]]["kind"], "gravel")

    def test_ocean_wave_clamp_bc1_and_inland_detection(self):
        import numpy as np

        sys.path.insert(0, str(REPO_ROOT / "tools"))
        import ocean_wave_clamp as owc

        # BC1 encode/decode round-trip for calm lake pixel block
        blk_in = np.broadcast_to(owc.LAKE_RGB, (4, 4, 3)).copy()
        encoded = owc.encode_bc1_block(blk_in)
        self.assertEqual(len(encoded), 8)
        decoded = owc.decode_bc1_block(encoded)
        self.assertLess(float(np.abs(decoded - blk_in).max()), 0.04)

        # Ring island with an enclosed inland lake in the center
        land = np.zeros((32, 32), dtype=bool)
        land[8:24, 8:24] = True
        land[12:20, 12:20] = False  # enclosed inland lake
        inland, sheltered, dist_m = owc.compute_inland_and_distance(land)
        self.assertTrue(bool(inland[16, 16]))
        self.assertFalse(bool(inland[0, 0]))
        self.assertEqual(float(dist_m[10, 10]), 0.0)
        self.assertGreater(float(dist_m[0, 0]), 100.0)

    def test_lowres_wall_filter_preserves_signage_and_roads(self):
        sys.path.insert(0, str(REPO_ROOT / "tools"))
        import ls_upgrade_bumps as lub

        for should_upgrade in ("im_concrete18", "sc01_rnad_wall_0002", "im_wall_plaster39", "me_bhhangerwall_02"):
            self.assertIsNotNone(lub.WALL_INCLUDE_RE.search(should_upgrade), should_upgrade)
            self.assertIsNone(lub.WALL_EXCLUDE_RE.search(should_upgrade), should_upgrade)
        for must_preserve in ("bank_sign_wall", "road_asphalt_01", "ih_redneon", "store_window_wall", "im_walloverlay01"):
            self.assertTrue(
                lub.WALL_EXCLUDE_RE.search(must_preserve) is not None
                or lub.WALL_INCLUDE_RE.search(must_preserve) is None,
                must_preserve,
            )

    def test_fix_high_altitude_mountain_weights(self):
        import numpy as np

        sys.path.insert(0, str(REPO_ROOT / "tools"))
        import fix_mountain_terrain as fmt

        w = np.zeros((2, 2, 4), dtype=np.uint8)
        w[..., 0] = 20
        w[..., 1] = 10
        w[..., 2] = 50
        w[..., 3] = 255
        z = np.array([[5.0, 20.0], [30.0, 170.0]], dtype=np.float32)
        out = fmt.fix_high_altitude_weights(w, z, min_elevation_m=25.0)
        # Coastal low-elevation pixels stay unchanged (preserve beach sand)
        self.assertEqual(int(out[0, 0, 2]), 50)
        self.assertEqual(int(out[0, 1, 2]), 50)
        # High-altitude mountain pixels route remainder (255 - 80 = 175) into ch2 (50 + 175 = 225)
        self.assertEqual(int(out[1, 0, 2]), 225)
        self.assertEqual(int(out[1, 1, 2]), 225)

    def test_smooth_coastal_heightfield_removes_blocky_drops_and_preserves_docks(self):
        import numpy as np

        sys.path.insert(0, str(REPO_ROOT / "tools"))
        import smooth_coastlines as sc

        # 32x32 heightfield with a sharp 1-pixel vertical drop (z=+4 -> z=-12) at x=16
        z = np.full((32, 32), -12.0, dtype=np.float32)
        z[:, :16] = 4.0
        kind = np.zeros((32, 32), dtype=np.uint8)
        # Mark rows 24..31 as paved concrete dock (kind=2): must remain sharp
        kind[24:, :16] = 2

        z_sm, stats = sc.smooth_coastal_heightfield(z, kind, passes=10)
        self.assertGreater(stats["before_vertical_drops"], 0)
        self.assertEqual(stats["after_vertical_drops"], 0)
        # Natural coast (row 10, col 15) should now be smoothly beveled (< 4.0)
        self.assertLess(float(z_sm[10, 15]), 3.5)
        # Paved concrete dock (row 28, col 14) must remain completely untouched at 4.0
        self.assertAlmostEqual(float(z_sm[28, 14]), 4.0, places=3)

    def test_feather_terrain_weights_smooths_natural_and_keeps_roads_sharp(self):
        import numpy as np

        sys.path.insert(0, str(REPO_ROOT / "tools"))
        import feather_terrain_gradients as ftg

        # 24x24 weight map: left half grass (ch0=255), right half sand/mud (ch0=0, ch1=255)
        w = np.zeros((24, 24, 4), dtype=np.uint8)
        w[:, :12, 0] = 255
        w[:, 12:, 1] = 255
        w[..., 3] = 255
        free = np.ones((24, 24), dtype=bool)
        free[18:, :] = False  # bottom rows = paved road: must stay razor-sharp!

        out = ftg.feather_terrain_weights(w, free, passes=5)
        # Natural grass/mud boundary (row 8, col 11..12) must be smoothly blended (neither 0 nor 255)
        self.assertGreater(int(out[8, 12, 0]), 20)
        self.assertLess(int(out[8, 11, 0]), 235)
        # Paved road edge (row 20, col 11..12) must stay razor-sharp
        self.assertEqual(int(out[20, 11, 0]), 255)
        self.assertEqual(int(out[20, 12, 0]), 0)

    def test_smooth_road_and_sidewalk_bumps_levels_spikes_only(self):
        import numpy as np

        sys.path.insert(0, str(REPO_ROOT / "tools"))
        import smooth_roads_and_seams as srs

        z = np.full((24, 24), 10.0, dtype=np.float32)
        kind = np.full((24, 24), 2, dtype=np.uint8)  # paved sidewalk
        z[12, 12] = 12.5  # sharp 2.5 m raised sidewalk bump!
        kind[4, 4] = 0
        z[4, 4] = 12.5    # natural unpaved terrain bump: must remain untouched

        z_sm, stats = srs.smooth_road_and_sidewalk_bumps(z, kind, passes=6, bump_thresh_m=0.14)
        self.assertGreater(stats["before_bumps"], 0)
        self.assertLess(float(z_sm[12, 12]), 10.8)
        self.assertAlmostEqual(float(z_sm[4, 4]), 12.5, places=3)

    def test_ground_type_atlas_classifies_all_surfaces(self):
        import numpy as np

        sys.path.insert(0, str(REPO_ROOT / "tools"))
        import ground_type_atlas as gta

        z = np.full((6, 6), 12.0, dtype=np.float32)
        z[:, 0] = -15.0  # Open Ocean
        z[:, 1] = -2.0   # Calm Inland/Harbor Water
        z[:, 4] = 2.0    # Coastal Beach Sand
        kind = np.zeros((6, 6), dtype=np.uint8)
        kind[:, 2] = 1   # Asphalt Road
        kind[:, 3] = 2   # Concrete Sidewalk
        kind[:, 4] = 3   # Sand

        cls, summary = gta.classify_island_ground(z, kind, x0=0, y0=0)
        self.assertEqual(int(cls[3, 0]), 0)
        self.assertEqual(int(cls[3, 1]), 1)
        self.assertEqual(int(cls[3, 2]), 2)
        self.assertEqual(int(cls[3, 3]), 3)
        self.assertEqual(int(cls[3, 4]), 8)
        self.assertIn("Lush Grass/Meadow", summary)

    def test_rock_include_regex_matches_boulders_and_cliffs(self):
        sys.path.insert(0, str(REPO_ROOT / "tools"))
        import ls_upgrade_bumps as ub

        for name in ("cs_cliff_rock_01", "mnt_boulder_granite", "canyon_scree_slate"):
            self.assertIsNotNone(ub.ROCK_INCLUDE_RE.search(name))
        self.assertIsNone(ub.ROCK_INCLUDE_RE.search("dt_storefront_sign_01"))

    def test_depress_terrain_under_road_segments_clears_zfighting_only(self):
        import numpy as np

        sys.path.insert(0, str(REPO_ROOT / "tools"))
        import depress_terrain_under_roads as dtr

        z = np.full((32, 32), 10.2, dtype=np.float32)  # terrain poking +0.2 m above road!
        kind = np.zeros((32, 32), dtype=np.uint8)
        kind[16, 6:26] = 1
        segs = np.array([[[6.0, 16.0, 10.0], [25.0, 16.0, 10.0]]], dtype=np.float32)

        z_clr, stats = dtr.depress_terrain_under_road_segments(z, kind, x0=0, y0=0, segments=segs, clearance_m=0.25)
        self.assertGreater(stats["depressed_px"], 0)
        # Road centerline depressed cleanly below 10.0 m (-0.25 m)
        self.assertAlmostEqual(float(z_clr[16, 15]), 9.75, places=2)
        # Off-road terrain far from road untouched
        self.assertAlmostEqual(float(z_clr[2, 15]), 10.2, places=2)

    def test_pack_road_graph_to_regions_sorts_by_y_and_packs_header(self):
        import numpy as np

        sys.path.insert(0, str(REPO_ROOT / "tools"))
        import build_path_regions as bpr

        pts = np.array(
            [[-10620.0, 8260.0, 30.0], [-10620.0, 8240.0, 30.0], [-10600.0, 8250.0, 30.0]],
            dtype=np.float32,
        )
        links = [(0, 1, 2, 2), (1, 2, 2, 2)]
        raw, stats = bpr.pack_road_graph_to_regions(pts, links)
        self.assertTrue(raw.startswith(b"OBPR"))
        self.assertEqual(stats["regions"], 1)
        self.assertEqual(stats["nodes"], 3)
        self.assertEqual(stats["links"], 4)


if __name__ == "__main__":
    unittest.main()

"""Unit tests for archetype substitution matrix and district native PBR rebuilder."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import build_substitution_matrix as bsm
import rebuild_pilot_district as rpd


class TestPilotDistrictRebuild(unittest.TestCase):
    def test_joaat_and_classification(self):
        self.assertEqual(bsm.joaat("vb_ca_jetty2"), 0x4EB114D8)
        cat, mode, target, lib, _ = bsm.classify_archetype("vb_ca_sml_opt_hdge1", "venice")
        self.assertEqual(cat, "urban_hedge")
        self.assertEqual(mode, "direct_native_swap")
        self.assertEqual(target, "veg_bush_neat_med_01")
        self.assertEqual(lib, "garden")

    def test_preserve_signage_and_road_markings(self):
        self.assertIsNotNone(rpd.PRESERVE_RE.search("dt1_billboard_01"))
        self.assertIsNotNone(rpd.PRESERVE_RE.search("cs_road_asphalt_marking"))
        self.assertIsNone(rpd.PRESERVE_RE.search("vb_05_plaster_wall_02"))

    def test_hue_preserving_tint_stays_in_valid_pbr_range(self):
        t = rpd.compute_hue_preserving_tint((240.0, 180.0, 160.0), (200.0, 200.0, 200.0))
        self.assertEqual(len(t), 3)
        for c in t:
            self.assertGreaterEqual(c, 0.04)
            self.assertLessEqual(c, 1.0)
        # Warm peach source should produce higher red tint than blue tint
        self.assertGreater(t[0], t[2])


if __name__ == "__main__":
    unittest.main()

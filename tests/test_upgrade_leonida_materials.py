"""Unit tests for native RAGE9 material upgrader and steep coastal terrain weights."""
import os
import sys
import unittest
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import fix_mountain_terrain as fmt
import upgrade_leonida_materials as ulm


class TestUpgradeLeonidaMaterials(unittest.TestCase):
    def test_all_flat_legacy_hashes_mapped(self):
        # Every flat plaster, asphalt, concrete, grass, and wood hash must map to a distinct high-detail hash
        for src_h, (new_dif, new_bump, new_det, tint_mul, bumpiness) in ulm.MATERIAL_UPGRADES.items():
            self.assertNotEqual(src_h, new_dif[0])
            self.assertGreater(new_dif[0], 0)
            self.assertGreater(new_bump[0], 0)
            self.assertGreater(new_det[0], 0)
            self.assertEqual(len(tint_mul), 3)
            self.assertGreaterEqual(bumpiness, 1.25)

    def test_tint_clamping(self):
        r, g, b = ulm.compute_upgraded_tint((0.8, 0.01, 1.2), (0.55, 0.55, 1.0))
        self.assertAlmostEqual(r, 0.44, places=4)
        self.assertAlmostEqual(g, 0.02, places=4)
        self.assertAlmostEqual(b, 1.0, places=4)

    def test_steep_coastal_bluff_clears_white_sand(self):
        # 5x5 grid with a steep coastal cliff at 16m elevation (slope > 0.35)
        h = np.array([
            [5, 8, 12, 16, 20],
            [5, 8, 12, 16, 20],
            [5, 8, 12, 16, 20],
            [5, 8, 12, 16, 20],
            [5, 8, 12, 16, 20],
        ], dtype=np.float32)
        w = np.zeros((5, 5, 4), dtype=np.uint8)
        w[..., 0] = 50  # grass
        w[..., 2] = 0   # rock -> remainder 205 would be white sand!
        out = fmt.fix_high_altitude_weights(w, h, min_elevation_m=25.0, steep_elevation_m=12.0, steep_slope_threshold=0.35, cell_size_m=1.0)
        # Low flat beach (5m) keeps sand remainder untouched
        self.assertEqual(int(out[2, 0, 2]), 0)
        # Steep coastal cliff at 16m routes white-sand remainder into rock (ch2)
        self.assertEqual(int(out[2, 3, 2]), 205)

    def test_asphalt_is_left_alone(self):
        for asphalt in (0x474B15E2FE77397E, 0x0EB83EC68BE50155):
            self.assertNotIn(asphalt, ulm.MATERIAL_UPGRADES)


if __name__ == "__main__":
    unittest.main()

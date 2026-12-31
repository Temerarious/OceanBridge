import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import ls_rocks as R  # noqa: E402


class Rocks(unittest.TestCase):
    def test_kinds(self):
        for name, kind in (("ab_canyon_rock_07", "cliff"), ("ab_peakscree_01", "scree"), ("ab_mntridge002", "soil"), ("ab_lushsoilscree", "scree"), ("ab_mudbank_003", "soil"), ("ab_mntridge001a", None),
                           ("ab_lushgrassrock3", None), ("mh_bridge_rock", None), ("im_wall33", None), ("og_erodedrock02", "cliff")):
            self.assertEqual(R.rock_kind(name), kind, name)

    def test_the_picture_repeats_twice_as_often_and_still_runs_on(self):
        uv = np.array([[3.0, 3.2], [3.9, 3.2], [3.0, 4.0], [-1.0, 0.0], [-0.1, 0.0], [-1.0, 0.8]])      # two pieces, whole pictures apart
        t = np.array([[0, 1, 2], [3, 4, 5]])
        new = R.twice(uv, t)
        self.assertLessEqual(np.abs(new).max(), 4)
        np.testing.assert_allclose(new[1] - new[0], [1.8, 0], atol=1e-9)
        np.testing.assert_allclose((new - 2 * uv) % 1, 0, atol=1e-9)

    def test_too_wide_a_piece(self):
        self.assertIsNone(R.twice(np.array([[-4.0, 0], [4.0, 0], [0, 1.0]]), np.array([[0, 1, 2]])))

    def test_a_light_rock_for_a_light_colour(self):
        rocks = {"cliff": [dict(mean=[90, 90, 90]), dict(mean=[200, 190, 180])]}
        self.assertEqual(R.pick("a", "cliff", R.linear([170, 160, 150]), rocks)["mean"][0], 200)

    def test_the_hue_stays_when_the_rock_is_too_dark(self):
        t = R.tint([.6, .5, .3], [128, 128, 128])
        self.assertAlmostEqual(t[0], 1.0)
        self.assertAlmostEqual(t[2] / t[0], .5)

    def test_only_unfit_rock_is_replaced(self):
        rocks = {"cliff": [dict(dif=[1, 0])], "scree": [dict(dif=[2, 0])], "soil": [dict(dif=[3, 0])]}
        self.assertFalse(R.wrong("cliff", 1, rocks))
        self.assertTrue(R.wrong("cliff", 9, rocks))
        self.assertTrue(R.wrong("soil", 2, rocks))


if __name__ == "__main__":
    unittest.main()

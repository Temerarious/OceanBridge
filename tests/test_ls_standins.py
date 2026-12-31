import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import ls_standins as F  # noqa: E402


class Standins(unittest.TestCase):
    def test_only_a_districts_far_picture(self):
        self.assertTrue(F.FAR.match("ab3_06_slod4"))
        for name in ("im_concrete13_slod1", "ab2_roads_stripe_slod1", "bridge_dirty_lod", "ab3_06_wall"):
            self.assertFalse(F.FAR.match(name), name)

    def test_land_rises_to_the_true_height_only_there(self):
        land, true, on = np.full((40, 40), 8.0, "f4"), np.full((40, 40), 10.0, "f4"), np.zeros((40, 40), bool)
        on[10:30, 10:30] = True
        new = F.raised(land, true, on, np.full((40, 40), np.inf, "f4"))
        self.assertTrue((new[on] == 10).all())
        self.assertTrue((new[~on] == 8).all())

    def test_land_stays_under_a_road(self):
        land, true, on = np.full((40, 40), 8.0, "f4"), np.full((40, 40), 10.0, "f4"), np.zeros((40, 40), bool)
        on[5:35, 5:35] = True
        floor = np.full((40, 40), np.inf, "f4")
        floor[18:22] = 9.5
        new = F.raised(land, true, on, floor)
        self.assertLess(new[18:22].max(), 9.5)
        self.assertTrue((new >= 8).all())
        self.assertEqual(new[8, 20], 10)


if __name__ == "__main__":
    unittest.main()

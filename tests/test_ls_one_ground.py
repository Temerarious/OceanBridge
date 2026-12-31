import struct
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import ls_drawn as D  # noqa: E402
import ls_one_ground as O  # noqa: E402


class OneGround(unittest.TestCase):
    def buffer(self):
        words = [0 | 1 << 7 | 2 << 14 | 5 << 21, 1 | 2 << 7 | 3 << 14, 2 | 3 << 7 | 4 << 14]
        return struct.pack("<3I", 1, 3, 5) + struct.pack("<4I", 2 << 7, 0, 0, 0) + struct.pack("<3I", *words) + struct.pack("<5H", 10, 11, 12, 13, 14)

    def test_only_the_chosen_triangles_become_points(self):
        ib = self.buffer()
        self.assertEqual(D.corners(ib).tolist(), [[10, 11, 12], [11, 12, 13], [12, 13, 14]])
        new = O.without(ib, np.array([True, False, False]))
        self.assertEqual(len(new), len(ib))
        self.assertEqual(D.corners(new).tolist(), [[10, 10, 10], [11, 12, 13], [12, 13, 14]])
        self.assertEqual(struct.unpack_from("<I", new, 28)[0] >> 21, 5)          # what stands above the corners stays

    def test_all_gone_leaves_an_empty_part(self):
        new = O.without(self.buffer(), np.array([True] * 3))
        self.assertEqual(len(D.corners(new)), 0)

    def test_the_old_ground_stays_beside_a_rock_where_the_land_dips(self):
        land, ground, drawn = np.full((60, 60), 10.0, "f4"), np.full((60, 60), 10.0, "f4"), np.full((60, 60), np.inf, "f4")
        drawn[28:32, 28:32] = 9.0                                                # a rock: the land lies below it, and below the ground beside it
        land[24:36, 24:36] = 8.7   # 1.3 m
        stay = O.gaps(land, ground, drawn)
        self.assertTrue(stay[26:34, 26:34].all())
        self.assertFalse(stay[:15].any() or stay[45:].any())
        self.assertFalse(O.gaps(np.full((60, 60), 9.5, "f4"), ground, drawn).any())      # half a metre does not show

    def test_a_buried_foot_does_not_hold_the_land_down(self):
        top, drawn, solid = np.full((20, 20), 10.0, "f4"), np.full((20, 20), np.inf, "f4"), np.full((20, 20), np.inf, "f4")
        drawn[5, 5], drawn[10, 10], drawn[15, 15] = 8.0, 10.05, 9.0
        solid[15, 15] = 9.0
        got = O.uncovered(top, drawn, solid)
        self.assertEqual((got[5, 5], round(float(got[10, 10]), 2), got[15, 15]), (np.inf, 10.05, 9.0))

    def test_what_counts_as_open_ground(self):
        native = 0x4DBD264EF25F1F6B
        for picture, name, yes in ((native, "ab_dryhills_01c", True), (native, "ab_dirtroad_01", False), (0xFFF1 << 48, "ab_lushgrass_01", True),
                                   (0xFFF1 << 48, "im_wall33", False), (0x1234, "ab_lushgrass_01", False), (native, "og_gav_rock02", False), (0xFFF1 << 48, "ab_peakscree_01", True)):
            self.assertEqual(O.open_ground(picture, name), yes, name)


if __name__ == "__main__":
    unittest.main()

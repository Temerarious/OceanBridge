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

    def test_what_counts_as_open_ground(self):
        native = 0x4DBD264EF25F1F6B
        for picture, name, yes in ((native, "ab_dryhills_01c", True), (native, "ab_dirtroad_01", False), (0xFFF1 << 48, "ab_lushgrass_01", True),
                                   (0xFFF1 << 48, "im_wall33", False), (0x1234, "ab_lushgrass_01", False), (native, "og_gav_rock02", False)):
            self.assertEqual(O.open_ground(picture, name), yes, name)


if __name__ == "__main__":
    unittest.main()

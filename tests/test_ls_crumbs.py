import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import ls_crumbs as C  # noqa: E402


def strip(x, n):
    """n squares in a row, two triangles each"""
    return np.array([t for i in range(n) for a in [x + i] for t in ([(a, 0, 0), (a + 1, 0, 0), (a + 1, 1, 0)], [(a, 0, 0), (a + 1, 1, 0), (a, 1, 0)])], float)


class Crumbs(unittest.TestCase):
    def test_pieces_that_touch_are_one(self):
        of = C.islands(np.concatenate([strip(0, 3), strip(10, 2)]))
        self.assertEqual(len(set(of[:6])), 1)
        self.assertEqual(len(set(of)), 2)

    def test_only_the_rest_of_a_piece_that_is_nearly_gone(self):
        first = np.concatenate([strip(0, 5), strip(10, 5)])
        now = first.copy()
        now[1:10] = now[1:10, :1]                  # of the first piece one triangle in ten is left
        now[10:13] = now[10:13, :1]                # of the second seven
        self.assertEqual(np.flatnonzero(C.crumbs(first, now)).tolist(), [0])
        self.assertFalse(C.crumbs(first, first).any())


if __name__ == "__main__":
    unittest.main()

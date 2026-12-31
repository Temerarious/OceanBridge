import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))
import ls_no_standins as N

FLAT = np.array([[[0, 0, 0], [4, 0, 0], [0, 4, 0]], [[4, 0, 0], [4, 4, 0], [0, 4, 0]]], float)


class Standins(unittest.TestCase):
    def test_same(self):
        t = np.concatenate([FLAT + .01, FLAT + [0, 0, .3], FLAT[:1] * .5])
        self.assertEqual(N.same(t, FLAT).tolist(), [True, True, False, False, False])

    def test_covered(self):
        t = np.concatenate([FLAT, FLAT + [50, 0, 0]])
        self.assertEqual(N.covered(t, FLAT + [0, 0, .4]).tolist(), [True, True, False, False])
        self.assertEqual(N.covered(t, FLAT[:, ::-1] + [0, 0, 3]).tolist(), [False] * 4)


if __name__ == '__main__':
    unittest.main()

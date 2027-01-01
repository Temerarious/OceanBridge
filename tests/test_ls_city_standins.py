import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tools'))
import ls_city_standins as C  # noqa: E402


class CityStandins(unittest.TestCase):
    def test_names(self):
        for n in ('dt1_02_rfl_proxy', 'bh1_05_shadowmesh', 'po1_03_shadprox', 'ap1_01_b_shadowonly'):
            self.assertTrue(C.standin(n) and C.SURE.search(n), n)
        self.assertTrue(C.standin('sc1_32_prox'))
        self.assertFalse(C.SURE.search('sc1_32_prox'))
        for n in ('kt1_09_lightproxya', 'ap1_01_d_lproxy_01', 'dt1_13_build1'):
            self.assertFalse(C.standin(n), n)

    def test_over_or_under(self):
        t = np.array([[[0, 0, 9], [4, 0, 9], [0, 4, 9]], [[8, 0, 0], [8, 4, 0], [8, 0, 4]]], float)      # one flat, one upright
        self.assertEqual(C.over_or_under(np.array([[1, 1, 0], [1, 1, 20], [3, 3, 0], [8, 1, 0]], float), t).tolist(), [True, True, False, False])


if __name__ == '__main__':
    unittest.main()

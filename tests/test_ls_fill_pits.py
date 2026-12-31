import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tools'))
import ls_fill_pits as F


class FillPits(unittest.TestCase):
    def setUp(self):
        self.k = np.repeat((20 + .5 * np.arange(30.0))[None], 30, 0)
        self.open = np.full(self.k.shape, np.inf)

    def test_a_pit_goes_and_the_slope_stays(self):
        k = self.k.copy()
        k[10:12, 10:12] -= 5
        self.assertLess(np.abs(F.fill(k, self.open) - self.k).max(), 1.1)
        np.testing.assert_array_equal(F.fill(self.k, self.open)[2:-2, 2:-2], self.k[2:-2, 2:-2])

    def test_filled_land_stays_under_what_is_drawn(self):
        k, roof = self.k.copy(), self.open.copy()
        k[10:12, 10:12] -= 5
        roof[10, 10] = 21
        got = F.fill(k, roof)
        self.assertLessEqual(got[9:12, 9:12][k[9:12, 9:12] < 21].max(), 21 - F.UNDER)

    def test_a_peak_goes_unless_the_original_has_it(self):
        k = self.k.copy()
        k[15, 15] += 6
        self.assertLess(F.fill(k, self.open, lambda z: np.abs(z - self.k))[15, 15], self.k[15, 15] + 1.1)
        self.assertEqual(F.fill(k, self.open, lambda z: np.abs(z - k))[15, 15], k[15, 15])

    def test_a_lowering_fades_out(self):
        was = np.full((40, 40), 10.0)
        k = was.copy()
        k[:, :10] = 8.5
        got = F.bank(was, k, np.ones(k.shape, bool))
        self.assertLessEqual(np.abs(np.diff(got, axis=1)).max(), F.SLOPE * F.STEP + 1e-6)
        np.testing.assert_array_equal(got[:, 25:], was[:, 25:])
        np.testing.assert_array_equal(F.bank(was, k, np.zeros(k.shape, bool)), k)


if __name__ == '__main__':
    unittest.main()

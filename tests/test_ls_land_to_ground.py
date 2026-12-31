import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import ls_land_to_ground as T
from ls_clear_ground import drawn_land


class Fit(unittest.TestCase):
    def test_heights_at_whole_metres(self):
        t = np.array([[[0, 0, 0], [4, 0, 4], [0, 4, 0]]], float)
        h = T.heights(t)
        self.assertEqual(len(h), 15)
        self.assertTrue(np.allclose(h[:, 2], h[:, 0]))
        self.assertEqual(len(T.heights(t[:0])), 0)

    def test_land_comes_up_and_goes_down_to_the_ground(self):
        y, x = np.mgrid[:60, :60].astype('f4')
        seen = x * .5 + np.sin(y / 4)
        for off in (-.4, .4):
            d = drawn_land(T.fit((seen + off).astype('f4'), seen)) - seen
            self.assertLess(d[4:-4, 4:-4].max(), .01)
            self.assertGreater(d[4:-4, 4:-4].min(), -.2)

    def test_what_is_far_away_or_unseen_stays(self):
        z = np.zeros((60, 60), 'f4')
        seen = np.full(z.shape, np.nan, 'f4')
        seen[:20, :20] = .5
        seen[40:, 40:] = 9
        got = T.fit(z, seen)
        self.assertTrue((got[30:] == 0).all())
        self.assertAlmostEqual(float(got[5, 5]), .45, 3)
        self.assertLess(np.abs(np.diff(got[5])).max(), .2)       # it dies away, no step

    def test_no_step_where_the_ground_leaves_the_land(self):
        z = np.zeros((40, 80), 'f4')
        seen = np.tile(np.arange(80) * .1, (40, 1)).astype('f4')
        got = T.fit(z, seen)
        self.assertLess(np.abs(np.diff(got, axis=1)).max(), .2)
        self.assertLess((drawn_land(got) - seen)[4:-4, 4:-4].max(), .01)
        self.assertAlmostEqual(float(got[20, 8]), .75, 2)
        self.assertEqual(float(got[20, 60]), 0)


if __name__ == '__main__':
    unittest.main()

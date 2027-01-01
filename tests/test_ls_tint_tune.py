import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import ls_city_ground as G
import ls_rocks as R
import ls_tint_tune as T

GRASS, LIGHT = G.NATIVE['grass'][0][T.DIFFUSE][0], [.21, .72, .07]


class Tune(unittest.TestCase):
    def test_lawn_is_natural_green_and_not_black(self):
        for now in ([.42, .86, .96], [.09, .2, .18]):
            c = T.linear(G.NATIVE['grass'][1]) * T.better(GRASS, now, {})
            self.assertTrue(.08 < c @ LIGHT < .14 and c[1] > c[0] > c[2], c)

    def test_finished_and_new_lawns_agree(self):
        old = [106, 135, 81]
        was = T.linear(old) * .62 / T.linear(T.GRASS_WAS)
        self.assertTrue(np.allclose(T.better(GRASS, was, {}), G.tint(old, 'grass'), atol=.02))

    def test_rock_gets_lighter_and_keeps_its_hue_and_order(self):
        rocks = {7: [180, 170, 160]}
        dark, mid = T.better(7, [.1, .08, .06], rocks), T.better(7, [.3, .24, .18], rocks)
        self.assertTrue(.1 < dark[0] < mid[0] <= 1)
        self.assertAlmostEqual(dark[1] / dark[0], .8, 3)
        self.assertEqual(R.lifted([.5, .5, .5]).tolist(), [.5, .5, .5])

    def test_others_stay(self):
        self.assertIsNone(T.better(GRASS, [.75, .75, .75], {}))
        self.assertIsNone(T.better(5, [.1, .1, .1], {}))


if __name__ == '__main__':
    unittest.main()

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tools'))
import ls_under_grass as G


class UnderGrass(unittest.TestCase):
    def test_the_same_colour_needs_no_tint(self):
        for t in G.tint((10, 120, 250), (10, 120, 250)):
            self.assertAlmostEqual(t, 1)

    def test_every_swap_only_tones_down(self):
        for light, has, wants in G.SWAP.values():
            self.assertNotIn(light, G.SWAP)
            for t in G.tint(has, wants):
                self.assertTrue(0 < t < 1)


if __name__ == '__main__':
    unittest.main()

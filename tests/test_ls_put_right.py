import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))
import ls_put_right as P
import ls_soft_ground as G


class PutRight(unittest.TestCase):
    def setUp(self):
        self.o = np.random.default_rng(5).uniform(0, 90, (400, 3, 3))

    def test_shift_is_found(self):
        d, share = P.shift(self.o[:150] - (4, -26, 7), self.o)
        self.assertEqual(d, (4, -26, 7))
        self.assertGreater(share, .95)

    def test_in_place(self):
        self.assertEqual(P.shift(self.o[:150], self.o)[0], (0, 0, 0))

    def test_strange_shape_gives_no_answer(self):
        self.assertIsNone(P.shift(np.random.default_rng(6).uniform(0, 90, (150, 3, 3)), self.o)[0])
        self.assertIsNone(P.shift(self.o[:0], self.o)[0])

    def test_names(self):
        t = np.array([[(0, 0, 0), (4, 0, 0), (0, 4, 0)], [(9, 0, 0), (13, 0, 0), (9, 4, 0)]], float)
        got = P.names_at(t[:1] * .5, G.Finder(t), ['road', 'grass'])
        self.assertEqual(list(got), [('road', 'road')])
        self.assertAlmostEqual(got['road', 'road'], 2)
        self.assertEqual(P.names_at(t + (0, 0, 1), G.Finder(t), ['road', 'grass']), {})
        thing = np.concatenate([t[:1] * .1, t + (0, 0, 2)])
        self.assertEqual(P.names_at(thing, G.Finder(t), ['road', 'grass']), {})


if __name__ == '__main__':
    unittest.main()

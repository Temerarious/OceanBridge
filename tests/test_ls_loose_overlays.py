import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))
import ls_loose_overlays as L  # noqa: E402
import ls_soft_ground as G  # noqa: E402


def quad(x0, y0, x1, y1, z):
    a, b, c, d = (x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)
    return np.array([(a, b, c), (a, c, d)], float)


class LooseOverlays(unittest.TestCase):
    def test_only_what_lies_wholly_on_a_surface_goes(self):
        road = quad(0, 0, 10, 10, 0)
        top = np.concatenate([quad(2, 2, 4, 4, .01), quad(2, 5, 4, 7, .09), quad(8, 2, 12, 4, .01), quad(5, 5, 6, 6, .5)])
        go = L.lies_on(top, G.Finder(road), np.ones(2, bool))
        self.assertEqual(go.tolist(), [True, True, True, True, False, False, False, False])

    def test_a_track_on_bare_earth_stays(self):
        earth = quad(0, 0, 10, 10, 0)
        self.assertFalse(L.lies_on(quad(2, 2, 4, 4, .01), G.Finder(earth), np.zeros(2, bool)).any())

    def test_how_much_of_a_layer_showed(self):
        layer, solid = quad(0, 0, 4, 4, .02), quad(0, 0, 8, 8, 0)
        alpha = np.array([[1, 0, 0], [1, 0, 0.]])               # fades from one corner
        p = np.array([(.01, .01, .02), (3.9, 3.9, .02), (6, 6, .02), (1, 1, 0.)])
        a = L.showing(p, G.Finder(layer), alpha, G.Finder(solid))
        self.assertGreater(a[0], .98)
        self.assertLess(a[1], .05)
        self.assertEqual(a[2:].tolist(), [2, 2])                # no layer there, or it is the solid surface itself

    def test_a_line_that_shows_in_the_middle_stays(self):
        a = np.array([(.4, .1), (1., .1), (0, .1), (0, .1), (.5, .1), (0, .1), (.5, .1)])
        there = a <= 1
        self.assertEqual(L.hardly(a, there, {('h', 'cs_rsn_sl_roadb_0001'): 1.0}).tolist(), [True, True])
        self.assertEqual(L.hardly(a, there, {('h', 'cs_rsn_sl_roadb_0005'): 1.0}).tolist(), [False, True])

    def test_tiles_of_the_city(self):
        files = {'lsc_10_20_00.zdr': [((0., 0., 5.), [])], 'obg_lsc_10_20_420_0.zdd': [((40., 10., 5.), []), (None, [])],
                 'lsc_11_20_00.zdr': [((900., 0., 5.), [])], 'lsd_10_20_00.zdr': [((0., 0., 5.), [])], 'lsc_12_20_00.zdr': [(None, [])]}
        near, far = ('a', (), (10, 10, 30, 30)), ('b', (), (5000, 0, 5100, 90))
        got = {c['name']: c for c in L.tiles([near, far], files)}
        self.assertEqual(sorted(got), ['lsc_10_20', 'lsc_11_20'])
        self.assertEqual(got['lsc_10_20']['files'], ['lsc_10_20_00.zdr', 'obg_lsc_10_20_420_0.zdd'])
        self.assertEqual((got['lsc_10_20']['all'], got['lsc_11_20']['all']), ([near], []))
        self.assertEqual([c['name'] for c in L.tiles([], files, (800, -10, 1000, 10))], ['lsc_11_20'])

    def test_kinds(self):
        c = {'stain': 'soft', 'wear': 'track', 'line': 'lift'}
        self.assertEqual(L.class_of({('h', 'stain'): 5.0}, c), 'soft')
        self.assertEqual(L.class_of({('h', 'stain'): 5.0, ('h', 'wear'): 2.0}, c), 'track')
        self.assertIsNone(L.class_of({('h', 'stain'): 5.0, ('h', 'road'): 2.0}, c))
        self.assertIsNone(L.class_of({('h', 'line'): 5.0}, c))
        self.assertIsNone(L.class_of({}, c))

    def test_painted_lines_and_road_edges_stay(self):
        c = {'cs_rsn_sl_roadb_0005': 'track', 'im_road_crossing': 'soft', 'im_road_017': 'track'}
        self.assertEqual(L.class_of({('h', 'im_road_017'): 5.0}, c), 'track')
        for name in ('cs_rsn_sl_roadb_0005', 'im_road_crossing'):
            self.assertIsNone(L.class_of({('h', name): 5.0}, c))
            self.assertIsNone(L.class_of({('h', 'im_road_017'): 5.0, ('h', name): 1.0}, c))


if __name__ == '__main__':
    unittest.main()

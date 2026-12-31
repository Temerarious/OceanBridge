import os
import struct
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tools'))
import ls_clear_ground as C
import ls_drawn as D


class Clear(unittest.TestCase):
    def road(self, bank=1.5, buried=.6):
        floor = np.full((40, 40), np.inf)
        floor[:, 15:26] = 10.0
        z = np.full((40, 40), 10.0 + bank)
        z[:, 15:26] = 10.0 + buried
        return z, floor

    def test_no_land_shows_through_a_wide_road(self):
        z, floor = self.road()
        on = np.isfinite(floor)
        self.assertTrue((C.drawn_land(z) > floor)[on].any())
        self.assertFalse((C.drawn_land(C.lower(z, floor)) > floor)[on].any())

    def test_odd_edges_are_covered_too(self):
        for shift in range(4):
            floor = np.full((40, 40), np.inf)
            floor[:, 11 + shift:22 + shift] = 10.0
            z = np.full((40, 40), 11.5)
            self.assertFalse((C.drawn_land(C.lower(z, floor)) > floor)[np.isfinite(floor)].any(), shift)

    def test_land_away_from_the_road_and_high_banks_stay(self):
        z, floor = self.road()
        got = C.lower(z, floor)
        np.testing.assert_array_equal(got[:, :12], z[:, :12])
        z, floor = self.road(bank=6.0)
        got = C.lower(z, floor)
        np.testing.assert_array_equal(got[:, :12], z[:, :12])
        self.assertGreater(got[:, :15].min(), 15.0)          # it gives way a little, but isn't pulled down to the road

    def test_a_slope_beside_a_road_gets_no_step(self):
        z = np.repeat((10 + .4 * np.arange(40.0))[None], 40, 0)
        floor = np.full((40, 40), np.inf)
        floor[:, 10:20] = z[:, 10:20] - .3
        got = C.lower(z, floor)
        self.assertFalse((C.drawn_land(got) > floor)[np.isfinite(floor)].any())
        self.assertLess(np.abs(np.diff(got, axis=1) - .4).max(), .6)

    def test_a_deep_hillside_goes_on_but_a_cellar_does_not(self):
        floor = np.full((9, 30), np.inf, '<f4')
        floor[:, :5] = 10
        x = np.arange(5, 30)
        height = np.where(x < 20, 10 - .3 * (x - 4), 0).astype('<f4')
        cell = 4 * 30 + x
        self.assertEqual(C.spread(floor, cell, height), 15)
        self.assertTrue(np.isinf(floor[4, 20:]).all())

    def test_a_floor_far_below_a_cliff_does_not_pull_the_land_down(self):
        z, floor = self.road()
        floor[:, 20:26] = -50.0
        z[:, 20:26] = -50.0
        self.assertGreater(C.lower(z, floor)[:, 15:20].min(), 9.0)

    def test_land_is_never_raised(self):
        z, floor = self.road(bank=-3.0, buried=-2.0)
        np.testing.assert_array_equal(C.lower(z, floor), z)

    def test_points_reach_the_corners_of_a_triangle(self):
        t = np.array([[[0, 0, 0], [3, 0, 0], [0, 3, 3.0]]])
        p = C.points(t)
        for corner in t[0]:
            self.assertLess(np.linalg.norm(p - corner, axis=1).min(), 1e-9)

    def test_walls_are_no_floor(self):
        t = np.array([[[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 0, 0], [1, 0, 0], [0, 0, 1]]], float)
        self.assertEqual(len(C.level(t)), 1)


class Drawn(unittest.TestCase):
    def test_corners_come_back_from_both_orders_of_axes(self):
        a, b, c = 1000, 70000, 300
        word = a << 8 | (b & 0xFF) | (b >> 8) << 32 | c << 48
        for short, want in ((2, (1010, 70020, 330)), (0, (330, 70020, 1010))):
            head = bytearray(128)
            struct.pack_into('<3f', head, 96, 10, 20, 30)
            struct.pack_into('<I', head, 108, short)
            struct.pack_into('<3f', head, 112, 1, 1, 1)
            np.testing.assert_allclose(D.positions(bytes(head) + struct.pack('<Q', word), 0, 1, 128)[0], want)

    def test_triangles_come_back_from_two_groups(self):
        ib = struct.pack('<3I', 0x80000000 | 2, 3, 7)
        ib += struct.pack('<4I', 3 | 1 << 7, 0, 0, 0) + struct.pack('<4I', 2, 4 | 2 << 16, 0, 0)
        ib += struct.pack('<3I', 0 | 1 << 7 | 2 << 14, 1 | 2 << 7 | 3 << 14, 0 | 1 << 7 | 2 << 14 | 1 << 21)
        ib += struct.pack('<7H', 5, 6, 7, 8, 9, 10, 11)
        self.assertEqual(D.corners(ib).tolist(), [[5, 6, 7], [6, 7, 8], [9, 10, 11]])


if __name__ == '__main__':
    unittest.main()

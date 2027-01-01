import struct
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import ls_vines as V  # noqa: E402


def row(x0, x1, y, slope=0.0):
    """leaves of an old row: a hull 1.2 m wide and 1.2 m high"""
    x = np.repeat(np.arange(x0, x1 + .01, .2), 9)
    n = len(x) // 9
    return np.c_[x, y + np.tile(np.repeat([-.6, 0, .6], 3), n), 50 + slope * x + np.tile([1.06, 1.66, 2.26], 3 * n)]


def leaf_cards():
    """a plant of two cards: one high up at either end"""
    pos = np.array([[0, 0, 1.], [.4, 0, 1], [0, 0, 2], [5.4, .5, 1], [5.8, .5, 1], [5.4, .5, 2]])
    return [(dict(dif=(1, 1)), pos, np.tile([0., 1, 0], (6, 1)), np.zeros((6, 2)), np.array([[0, 1, 2], [3, 4, 5]]), np.array([0, 1]))]


class Vines(unittest.TestCase):
    def test_rows_and_gaps_are_told_apart(self):
        p = np.concatenate([row(0, 20, 0), row(24, 40, 0), row(0, 20, 4.5)])
        label = V.stretches(p)
        self.assertEqual(len(set(label.tolist())), 3)
        self.assertEqual(len(set(label[p[:, 1] > 3].tolist())), 1)

    def test_the_line_follows_the_slope(self):
        along, at = V.line(row(0, 30, 7, .2))
        self.assertAlmostEqual(along[-1], 30, places=1)
        self.assertTrue((np.abs(at[:, 1] - 7) < .05).all())
        self.assertTrue((np.abs(at[:, 2] - 50 - .2 * at[:, 0] - V.MIDDLE) < .1).all())

    def test_plants_cover_the_whole_stretch_and_stay_the_same(self):
        for long in (.8, 5.9, 31.4):
            some = V.plants(long, (1.5, 2.5))
            self.assertLessEqual(some[0][1], 0)
            self.assertGreaterEqual(some[-1][1] + V.LONG, long)
            self.assertEqual(some, V.plants(long, (1.5, 2.5)))

    def test_a_plant_lies_on_its_row_and_nothing_passes_the_end(self):
        along, places = np.array([0., 10.]), np.array([[100., 200, 51.66], [100, 210, 53.66]])      # to the north, uphill
        (_, p, n, _, t), = V.laid(leaf_cards(), 0, 0, False, along, places)
        self.assertEqual(len(t), 2)
        np.testing.assert_allclose(p[0], [100, 200, 51], atol=1e-6)                                 # the foot of the stem is at 50
        np.testing.assert_allclose(p[3], [99.5, 205.4, 51 + 1.08], atol=1e-6)
        np.testing.assert_allclose(n[0], [-1, 0, 0], atol=1e-6)
        (_, _, _, _, t), = V.laid(leaf_cards(), 0, 6, False, along, places)
        self.assertEqual(len(t), 1)
        self.assertEqual(V.laid(leaf_cards(), 0, 11, False, along, places), [])

    def test_the_middle_counts_surface_not_corners(self):
        big, small = np.array([[0, 0, 2.], [3, 0, 2], [0, 3, 2]]), np.array([[0, 0, 1.], [.1, 0, 1], [0, .1, 1]])
        t = np.arange(12).reshape(-1, 3)
        self.assertEqual(V.middle([(None, np.concatenate([big, small, small, small]), None, None, t, None)]), 2)

    def test_cards_are_found_by_their_corners(self):
        pos = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [5, 0, 0], [6, 0, 0], [5, 1, 0], [1, 0, 0]], float)
        c = V.cards(np.array([[0, 1, 2], [7, 3, 2], [4, 5, 6]]), pos)
        self.assertEqual(c[0], c[1])
        self.assertNotEqual(c[0], c[2])

    def test_points_are_read_in_each_order_of_axes(self):
        for order, axes in {0: (2, 1, 0), 1: (2, 0, 1), 2: (0, 1, 2)}.items():
            a, b, c = 70000, 300, 5                 # two with 24 bits, the last with 16
            head = bytearray(128)
            struct.pack_into("<3f", head, 96, 0, 0, 0)
            struct.pack_into("<I", head, 108, order)
            struct.pack_into("<3f", head, 112, 1, 1, 1)
            p = V.positions(bytes(head) + struct.pack("<Q", a << 8 | b & 255 | (b >> 8) << 32 | c << 48), 0, 1, 128)[0]
            self.assertEqual([p[k] for k in axes], [a, b, c])

    def test_leaves_show_on_both_sides(self):
        pos, up = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float), np.tile([0., 0, 1], (3, 1))
        _, p, n, _, t = V.two_sided((None, pos, up, np.zeros((3, 2)), np.array([[0, 2, 1]])))
        f = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
        self.assertEqual(f[:, 2].tolist(), [1, -1])
        self.assertTrue((n[:, 2] == 1).all())

    def test_no_part_has_too_many_points(self):
        one = (dict(dif=(1, 1)), np.zeros((9000, 3)), np.zeros((9000, 3)), np.zeros((9000, 2)), np.array([[0, 1, 8999]]))
        other = (dict(dif=(2, 2)), *one[1:])
        out = V.joined([one, other, one, one])
        self.assertEqual([len(p[1]) for p in out], [18000, 9000, 9000])
        self.assertEqual(out[0][4][1].tolist(), [9000, 9001, 17999])

    def test_files_are_about_the_same_size(self):
        blocks = [(f"b{i}{k}", i * 60, k * 60, 1 + (i + k) % 3) for i in range(6) for k in range(5)]
        of = V.shared(blocks, 5)
        total = [sum(b[3] for b in blocks if of[b[0]] == n) for n in range(5)]
        self.assertEqual(len(of), 30)
        self.assertLess(max(total), 1.5 * min(total))


if __name__ == "__main__":
    unittest.main()

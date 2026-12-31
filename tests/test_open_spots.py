import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dev" / "map"))
import open_spots as O  # noqa: E402


def sheet(corners):
    a, b, c, d = map(np.array, corners)
    return np.array([[a, b, c], [a, c, d]], float)


GROUND = sheet([(-50, -50, 0), (50, -50, 0), (50, 50, 0), (-50, 50, 0)])


def box(x, y, size, high):
    """a closed house whose outer sides face out"""
    s = size
    p = lambda i, j, k: (x + i * s, y + j * s, k * high)  # noqa: E731
    return np.concatenate([sheet(q) for q in (
        [p(-1, -1, 1), p(1, -1, 1), p(1, 1, 1), p(-1, 1, 1)], [p(-1, -1, 0), p(1, -1, 0), p(1, -1, 1), p(-1, -1, 1)],
        [p(1, -1, 0), p(1, 1, 0), p(1, 1, 1), p(1, -1, 1)], [p(1, 1, 0), p(-1, 1, 0), p(-1, 1, 1), p(1, 1, 1)],
        [p(-1, 1, 0), p(-1, -1, 0), p(-1, -1, 1), p(-1, 1, 1)])])


class OpenSpots(unittest.TestCase):
    def test_street_beside_a_house(self):
        self.assertEqual(O.trouble(np.array([0, 0, 2.]), np.concatenate([GROUND, box(15, 0, 6, 10)])), "")

    def test_inside_a_house(self):
        self.assertIn("inside", O.trouble(np.array([15, 0, 3.]), np.concatenate([GROUND, box(15, 0, 6, 10)])))

    def test_against_a_wall(self):
        self.assertIn("away", O.trouble(np.array([8.2, 0, 2.]), np.concatenate([GROUND, box(15, 0, 6, 10)])))

    def test_under_the_ground(self):
        self.assertTrue(O.trouble(np.array([0, 0, -5.]), GROUND))
        self.assertTrue(O.trouble(np.array([0, 0, 2.]), np.zeros((0, 3, 3))))

    def test_aim(self):
        yaw, pitch = O.aim(np.array([0, 0, 0.]), (0, 10, 10))
        self.assertAlmostEqual(yaw, 90)
        self.assertAlmostEqual(pitch, 45)


class Plants(unittest.TestCase):
    def test_no_camera_in_a_tree_or_behind_one(self):
        at, to = np.zeros(3), np.array([30., 0, 0])
        plant = lambda x, y, far: np.array([[x, y, 0, far]], float)
        self.assertTrue(O.leaves(at, to, plant(7, 5, 160)))
        self.assertTrue(O.leaves(at, to, plant(20, 2, 160)))
        self.assertFalse(O.leaves(at, to, plant(20, 12, 160)))
        self.assertFalse(O.leaves(at, to, plant(7, 5, 80)))
        self.assertTrue(O.leaves(at, None, plant(2, 2, 80)))


if __name__ == "__main__":
    unittest.main()

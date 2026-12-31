import os
import struct
import sys
import types
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tools'))
import ls_drawn as D
import ls_pavement as V


class Pavement(unittest.TestCase):
    def test_only_open_paved_ground_counts(self):
        p = np.zeros(4)
        far = 1e9
        layers = np.array([[0, far], [0, 3.0], [0, far], [-2.0, far]])
        mats = np.array([[1, 255], [1, 1], [46, 255], [1, 255]])
        self.assertEqual(V.outdoors(p, layers, mats), .25)

    def test_a_slope_stays_a_slope(self):
        x, y = np.meshgrid(np.arange(5.0), np.arange(5.0))
        up = V.lift(x.ravel(), y.ravel(), .4 + .02 * x.ravel())
        np.testing.assert_allclose(up(np.array([0, 4.0]), np.array([2, 2.0])), [.4, .48], atol=1e-9)

    def test_a_part_comes_up_and_keeps_its_place(self):
        p = np.array([[0, 0, 1.0], [4, 0, 1.1], [0, 6, 1.2]])
        gfx = bytearray(128 + 24 + 28)
        lo, size = p.min(0), np.ptp(p, axis=0)
        scale = size / [0xFFFF, 0xFFFFFF, 0xFFFFFF]
        x, y, z = (np.rint((p - lo) / scale)).astype(int).T
        struct.pack_into('<3f', gfx, 96, lo[2], lo[1], lo[0])
        struct.pack_into('<3f', gfx, 112, scale[2], scale[1], scale[0])
        struct.pack_into('<3Q', gfx, 128, *(int(c) << 8 | int(b) & 0xFF | int(b) >> 8 << 32 | int(a) << 48 for a, b, c in zip(x, y, z)))
        struct.pack_into('<3I', gfx, 152, 0x80000001, 1, 3)
        struct.pack_into('<I', gfx, 152 + 12 + 12, 2048 + 17)
        box = types.SimpleNamespace
        g = box(vb=box(data=0), ib=box(data=152), slots=[(0, 128, 8, 16)], vertices=3)
        V.raise_part(box(gfx=gfx), g, lambda u, v: np.full(len(u), .5))
        np.testing.assert_allclose(D.positions(bytes(gfx), 0, 3, 128), p + [0, 0, .5], atol=1e-4)
        self.assertEqual(struct.unpack_from('<I', gfx, 176)[0], 2048 + 17 + 8)


if __name__ == '__main__':
    unittest.main()

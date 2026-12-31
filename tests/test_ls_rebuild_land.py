import os
import struct
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tools'))
import ls_rebuild_land as R


class RebuildLand(unittest.TestCase):
    def test_beach_stays_sand_and_high_ground_becomes_earth(self):
        w = np.zeros((4, 4, 4), np.uint8)
        w[..., 0] = 100
        low, high = R.earth_for_sand(w, np.full((4, 4), 2.0), False), R.earth_for_sand(w, np.full((4, 4), 30.0), False)
        self.assertEqual(low[..., 2].max(), 0)
        self.assertEqual(high[..., 2].min(), 155)
        self.assertEqual(w[..., 2].max(), 0)

    def test_level_ground_inland_is_not_beach(self):
        w = np.zeros((4, 4, 4), np.uint8)
        z = np.full((4, 4), 5.0)
        self.assertEqual(R.earth_for_sand(w, z, False)[..., 2].max(), 0)
        self.assertEqual(R.earth_for_sand(w, z, True)[..., 2].min(), 255)

    def test_the_ground_set_must_be_clear(self):
        looks = {'a': {'sign': '1122334455667788'}, 'b': {'sign': '99AABBCCDDEEFF00'}}
        a, b = (struct.pack('<Q', int(v['sign'], 16)) for v in looks.values())
        self.assertEqual(R.look_of(b'xx' + b, looks), 'b')
        for data in (b'nothing', a + b):
            with self.assertRaises(ValueError):
                R.look_of(data, looks)


if __name__ == '__main__':
    unittest.main()

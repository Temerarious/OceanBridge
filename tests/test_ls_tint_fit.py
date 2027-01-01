import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import ls_tint_fit as F


class Fit(unittest.TestCase):
    def test_a_dark_picture_is_not_darkened_twice(self):
        roof = [88, 88, 88]
        new = F.better(F.linear(roof), roof, [.1, .1, .1])
        self.assertTrue(np.allclose(new, 1))

    def test_the_new_tint_gives_the_old_colour(self):
        want = F.linear([120, 100, 80])
        self.assertTrue(np.allclose(F.linear([200, 200, 190]) * F.better(want, [200, 200, 190], [.02, .02, .02]), want))

    def test_good_and_bright_tints_stay(self):
        white, want = [255, 255, 255], [.3, .3, .3]
        self.assertIsNone(F.better(want, white, [.3, .3, .3]))
        self.assertIsNone(F.better(want, white, [.2, .2, .2]))
        self.assertIsNone(F.better(want, white, [1, 1, 1]))
        self.assertIsNone(F.better([.9, .9, .9], [40, 40, 40], [1, 1, 1]))      # a tint cannot lighten

    def test_undo_writes_the_old_numbers(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / 'a.zdr').write_bytes(bytes(4) + struct.pack('<3f', 1, 1, 1) + b'end')
            (Path(d) / 'undo.json').write_text(json.dumps({'a.zdr': [[4, [.25, .5, .75]]]}))
            F.main(d, '', '', '', d + '/undo.json', 'undo')
            self.assertEqual((Path(d) / 'a.zdr').read_bytes(), bytes(4) + struct.pack('<3f', .25, .5, .75) + b'end')


if __name__ == '__main__':
    unittest.main()

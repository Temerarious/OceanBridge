import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import ls_light_ground as L
import ls_soft_ground as G


class Light(unittest.TestCase):
    def test_dark_points_come_nearer_to_bright_ones_in_the_same_order(self):
        v = G.lighter([.3, .54, 1])
        self.assertTrue(v[0] > .7 and v[1] > .85 and v[2] == 1 and v[0] < v[1])

    def test_new_pieces_and_finished_ones_get_the_same_colour(self):
        old, share, means = np.array([[.05, .04, .02]]), np.array([[1.0]]), np.array([[.3, .25, .2]])
        new = G.tint(old, share, means)
        with mock.patch.object(G, 'lighter', lambda t: t):
            was = G.tint(old, share, means)
        raw = b'head' + np.c_[was, [[255]]].astype(np.uint8).tobytes() + b'end'
        out, least = L.lifted(raw, [(4, 1)])
        self.assertLessEqual(np.abs(np.frombuffer(out[4:7], np.uint8).astype(int) - new[0].astype(int)).max(), 1)
        self.assertEqual((out[:4], out[7:], least), (b'head', b'\xffend', was.min()))

    def test_what_is_no_colour_is_refused(self):
        with self.assertRaises(ValueError):
            L.lifted(struct.pack('<2I', 0x10203040, 0x10203040), [(0, 2)])

    def test_undo_needs_every_old_file(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / 'new').mkdir(), (Path(d) / 'new' / 'a.zdr').write_bytes(b'new')
            with self.assertRaises(SystemExit):
                L.main('', d + '/old', 'undo', d + '/new')
            (Path(d) / 'old' / '0-new').mkdir(parents=True), (Path(d) / 'old' / '0-new' / 'a.zdr').write_bytes(b'old')
            L.main('', d + '/old', 'undo', d + '/new')
            self.assertEqual((Path(d) / 'new' / 'a.zdr').read_bytes(), b'old')


if __name__ == '__main__':
    unittest.main()

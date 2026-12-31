import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import ls_ground_paint as P

USUAL = dict(settings=[float(i) for i in range(184)], places={'2': [222, 22], '3': [333, 33]})


def tile(family=P.FAMILY):
    s = bytearray(0x1000)
    lead = lambda o, to: struct.pack_into('<Q', s, o, P.S0 + to)
    lead(0x10, 0x100), lead(0x110, 0x140), lead(0x140, 0x180), struct.pack_into('<H', s, 0x118, 1)
    struct.pack_into('<I', s, 0x180, family), lead(0x188, 0x200)
    a = 0x210
    struct.pack_into('<4f', s, a + 480, 7, 7, 7, 7)
    for i, place in enumerate((2, 3, 9)):
        way, rec = 0x600 + 0x80 * i, 0x800 + 0x40 * i
        lead(a + P.SETTINGS + 8 * place, way), lead(way + 0x30, rec + 16)
        struct.pack_into('<Q', s, rec + 24, 100 + place), struct.pack_into('<I', s, rec + 8, place)
    return bytes(s)


class Paint(unittest.TestCase):
    def test_settings_and_extra_pictures_change_and_nothing_else(self):
        s, n = tile(), P.painted(tile(), USUAL)
        v = struct.unpack_from('<184f', n, 0x210)
        self.assertEqual((v[0], v[119], v[120:124], v[183]), (0, 119, (7, 7, 7, 7), 183))
        self.assertEqual([struct.unpack_from('<Q', n, 0x800 + 0x40 * i + 24)[0] for i in range(3)], [222, 333, 109])
        self.assertEqual((len(n), n[:0x210], n[0x900:]), (len(s), s[:0x210], s[0x900:]))

    def test_other_paint_is_left(self):
        self.assertIsNone(P.painted(tile(5), USUAL))

    def test_undo(self):
        with tempfile.TemporaryDirectory() as d:
            raw = b'RSC8' + bytes(4) + struct.pack('<I', 0x1000) + bytes(4) + tile() + b'rest'
            Path(d, 'a.zdr').write_bytes(raw), Path(d, 'u.txt').write_text(json.dumps(USUAL))
            P.main(d + '/u.txt', d, d + '/undo.json', 'write')
            self.assertNotEqual(Path(d, 'a.zdr').read_bytes(), raw)
            P.main(d + '/u.txt', d, d + '/undo.json', 'undo')
            self.assertEqual(Path(d, 'a.zdr').read_bytes(), raw)


if __name__ == '__main__':
    unittest.main()

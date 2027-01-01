import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import ls_soft_edges as E
from test_ls_ground_paint import tile

AT = 0x210 + E.SOFTNESS


def ground(family=E.FAMILY, soft=.6):
    s = bytearray(tile(family))
    struct.pack_into('<4f', s, AT, *[soft] * 4)
    return s


def library():
    s = ground() + bytes(0x200)             # a table with the same model twice
    struct.pack_into('<Q', s, 0x30, E.S0 + 0x1000), struct.pack_into('<H', s, 0x38, 2)
    struct.pack_into('<2Q', s, 0x1000, E.S0 + 0x1100, E.S0 + 0x1100)
    struct.pack_into('<Q', s, 0x1110, E.S0 + 0x100)
    struct.pack_into('<Q', s, 0x10, 0)
    return s


def packed(s):
    return b'RSC8' + bytes(4) + struct.pack('<I', len(s)) + bytes(4) + bytes(s) + b'rest'


class Edges(unittest.TestCase):
    def test_finds_ground_in_both_kinds_of_file(self):
        self.assertEqual(E.spots(ground(), False), [AT])
        self.assertEqual(E.spots(library(), True), [AT])
        self.assertEqual(E.spots(ground(5), False), [])

    def test_only_the_softness_changes_and_undo_puts_it_back(self):
        with tempfile.TemporaryDirectory() as d:
            raw = {'a.zdr': packed(ground()), 'b.zdd': packed(library()), 'c.zdr': packed(ground(5))}
            for n, b in raw.items():
                Path(d, n).write_bytes(b)
            E.main('.95', d + '/undo.json', d)
            self.assertEqual(Path(d, 'a.zdr').read_bytes(), raw['a.zdr'])
            for _ in range(2):                  # a second time must not lose the first values
                E.main('.95', d + '/undo.json', 'write', d)
            for n in ('a.zdr', 'b.zdd'):
                new = Path(d, n).read_bytes()
                self.assertEqual((new[:16 + AT], new[32 + AT:]), (raw[n][:16 + AT], raw[n][32 + AT:]))
                self.assertEqual(new[16 + AT:32 + AT], struct.pack('<4f', *[.95] * 4))
            self.assertEqual(Path(d, 'c.zdr').read_bytes(), raw['c.zdr'])
            E.main('.95', d + '/undo.json', 'undo', d)
            self.assertEqual({n: Path(d, n).read_bytes() for n in raw}, raw)

    def test_stops_where_no_softness_stands(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, 'a.zdr').write_bytes(packed(ground(soft=7.)))
            with self.assertRaises(ValueError):
                E.main('.95', d + '/undo.json', 'write', d)


if __name__ == '__main__':
    unittest.main()

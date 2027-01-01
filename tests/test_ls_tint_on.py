import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import ls_tint_on as T
from test_ls_ground_paint import tile
from test_ls_soft_edges import packed

AT = 0x200 + T.CONST_AT + 4 * T.SWITCH


def wall(on=0., tint=(.2, .3, .4), family=T.BUILDING_SHADER):
    s = bytearray(tile(family))
    struct.pack_into('<4f', s, AT, on, *tint)
    return packed(s)


class TintOn(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.d = Path(d.name)
        (self.d / 'pack').mkdir()
        self.f, self.undo, self.pack = self.d / 'pack' / 'a.zdr', str(self.d / 'undo.json'), str(self.d / 'pack')

    def test_only_the_switch_changes_and_undo_puts_it_back(self):
        old = wall()
        self.f.write_bytes(old)
        T.main(self.undo, self.pack)
        self.assertEqual(self.f.read_bytes(), old)
        T.main(self.undo, 'write', self.pack)
        new = self.f.read_bytes()
        self.assertEqual(new, old[:16 + AT] + struct.pack('<f', 1) + old[20 + AT:])
        T.main(self.undo, 'write', self.pack)                       # once more changes nothing and keeps the undo list
        T.main(self.undo, 'undo', self.pack)
        self.assertEqual(self.f.read_bytes(), old)

    def test_others_stay_as_they_are(self):
        for raw in (wall(tint=(1., 1., 1.)), wall(on=1.), wall(family=5), wall(tint=(.2, 7., .4))):
            self.f.write_bytes(raw)
            self.assertEqual(T.look(str(self.f)), [])

    def test_undo_refuses_another_file(self):
        self.f.write_bytes(wall())
        T.main(self.undo, 'write', self.pack)
        self.f.write_bytes(wall())
        with self.assertRaises(ValueError):
            T.main(self.undo, 'undo', self.pack)


if __name__ == '__main__':
    unittest.main()

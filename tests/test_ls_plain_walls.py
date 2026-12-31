import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import ls_plain_walls as W  # noqa: E402

OLD = [0.] * 60
OLD[3], OLD[40:48] = 1.3, [.36, .36, .36, 1, .7, .9, 20, 20]
NATIVE = [0.] * 60
NATIVE[3], NATIVE[40:48] = .2, [.5, .5, .5, 1, 0, 0, 6, 6]


class PlainWalls(unittest.TestCase):
    def test_wall(self):
        n = W.repaired(0xA13FA6986239067D, OLD)
        self.assertEqual(n[40:43], OLD[40:43])
        self.assertEqual(n[46:48], [24, 24])

    def test_rebuilt_fronts_keep_their_picture(self):
        self.assertIsNone(W.repaired(0x331C52682DA10FFB, NATIVE))
        self.assertIsNotNone(W.repaired(0x331C52682DA10FFB, OLD))

    def test_wood_gets_its_light_back(self):
        self.assertAlmostEqual(W.repaired(W.WOOD, OLD)[40], .5)

    def test_other_pictures_stay(self):
        self.assertIsNone(W.repaired(0x1234, OLD))

    def test_a_second_pass_changes_nothing(self):
        self.assertFalse({v[0][0] for v in W.WALLS.values()} & set(W.WALLS))


if __name__ == "__main__":
    unittest.main()

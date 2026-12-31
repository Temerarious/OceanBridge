import struct
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import ls_true_relief as T  # noqa: E402


def material(n, strength):
    q = [0.0] * 60
    q[3], q[44:48] = strength, [0.0, 1.0, 6.0, 6.0]
    return dict(dif=[n, 1], bump=[n + 1000, 2], detail=[n + 2000, 3], consts=struct.pack("<60f", *q).hex())


class Relief(unittest.TestCase):
    def setUp(self):
        self.mats = [material(n, 0.5) for n in range(1, 40)]
        self.by = {m["dif"][0]: i for i, m in enumerate(self.mats)}

    def ask(self, picture, bump, strength):
        return T.wanted(picture, bump, strength, self.by, self.mats)

    def test_native_picture_gets_its_own_relief(self):
        self.assertIsNone(self.ask(5, 1005, 1.2))
        self.assertEqual(self.ask(5, 1009, 1.2), ([1005, 2], 0.5, [2005, 3], (0.0, 1.0, 6.0, 6.0)))

    def test_own_pictures(self):
        self.assertEqual(self.ask(999, T.TAR, 1.25)[0], [1029, 2])
        self.assertEqual(self.ask(999, 77, 1.2), (None, 0.6, None, None))
        self.assertIsNone(self.ask(999, 77, 0.6))


if __name__ == "__main__":
    unittest.main()

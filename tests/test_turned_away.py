import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dev" / "map"))
import look  # noqa: E402

LOG = r"""[WARN] [vise-vfs] [stream:sync_error] C:\x\addon\lssoft\a.zdr (RegisterStreamingFile failed or returned an invalid streaming index)
[WARN] [vise-vfs] [stream:sync_error] C:\x\addon\lssoft\b.zdr (RegisterStreamingFile failed or returned an invalid streaming index)
[WARN] [vise-vfs] streaming pool headroom: ztyp=1179/7500 free, zdr=0/172000 free [LOW], zdd=49/52700 free [LOW]
"""


class TurnedAway(unittest.TestCase):
    def test_lines(self):
        self.assertEqual(look.turned_away(LOG), ["TURNED AWAY BY THE GAME: 2 files of lssoft", "FULL: no room for another zdr"])
        self.assertEqual(look.turned_away("all is well"), [])


if __name__ == "__main__":
    unittest.main()

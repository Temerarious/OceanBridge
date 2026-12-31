import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dev" / "map"))
import test_drive as T  # noqa: E402


def write(root, files):
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text, "utf-8")


def read(root):
    return {p.relative_to(root).as_posix(): p.read_text("utf-8") for p in root.rglob("*") if p.is_file()}


class PutBack(unittest.TestCase):
    def test_saves_are_exactly_as_before(self):
        with tempfile.TemporaryDirectory() as d:
            kept, saves, aside = (Path(d) / n for n in ("kept", "saves", "aside"))
            before = {"slot/v1/0": "mine", "slot/v2/0": "mine too"}
            write(kept, before)
            write(saves, {"slot/v2/0": "changed", "slot/v3/0": "by the test"})
            T.put_back(kept, saves, aside)
            self.assertEqual(read(saves), before)
            self.assertFalse((saves / "slot/v3").exists())
            self.assertEqual(read(aside), {"slot/v3/0": "by the test"})


if __name__ == "__main__":
    unittest.main()

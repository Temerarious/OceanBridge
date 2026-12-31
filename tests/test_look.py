import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dev" / "map"))
import look  # noqa: E402


class Look(unittest.TestCase):
    def test_view_line(self):
        self.assertEqual(look.parse_view("wall_a -10 20.5 30 90 -5 60".split()), ("wall_a", [-10, 20.5, 30, 90, -5, 60]))
        for bad in ("a 1 2 3", "../x 1 2 3 4 5 60", "a 1 2 3 4 5 0", "a 1 2 3 4 5 b"):
            with self.assertRaises(ValueError):
                look.parse_view(bad.split())

    def test_only_the_answer_to_this_view_counts(self):
        self.assertEqual(look.answer("7 ready\n", 7), "ready")
        self.assertEqual(look.answer("7 late\n", 7), "late")
        self.assertIsNone(look.answer("6 ready\n", 7))
        self.assertIsNone(look.answer("", 7))

    def test_starts_are_counted_by_their_own_line(self):
        self.assertEqual(look.starts("[00:52:24] ocean-bridge: v0.3.0 started (loader=ViceHook)\n[00:52:25] builder not started yet\n[00:58:11] ocean-bridge: v0.3.0 started (loader=ViceHook)\n"), 2)


if __name__ == "__main__":
    unittest.main()

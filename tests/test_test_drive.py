import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dev" / "map"))
from test_drive import kept_size, read_loader_log, verdict

LOG = ("[INFO] stream sync: bound=0 addons=7743 map_types=11 failures=570\n"
       "[INFO] streaming pool headroom: ztyp=1181/7500 free, zdr=0/172000 free [LOW], zdd=186/52700 free\n")
GOOD = {"failures": 0, "free": {"zdr": 552}}


class TestDriveVerdict(unittest.TestCase):
    def test_reads_refusals_and_free_places(self):
        self.assertEqual(read_loader_log(LOG), {"failures": 570, "free": {"ztyp": 1181, "zdr": 0, "zdd": 186}})

    def test_refused_files_fail_the_run(self):
        self.assertEqual(len(verdict(0, read_loader_log(LOG), False, True)), 2)

    def test_clean_run_passes(self):
        self.assertEqual(verdict(0, GOOD, False, True), [])

    def test_untrusted_frame_times_do_not_hide_or_fail_the_map(self):
        self.assertEqual(verdict(21, GOOD, False, True), [])
        self.assertTrue(verdict(21, GOOD, False, False))

    def test_crash_time_limit_and_missing_report_fail(self):
        self.assertTrue(verdict(3221225477, GOOD, True, False))
        self.assertTrue(verdict(None, GOOD, False, True))
        self.assertTrue(verdict(0, GOOD, False, False))
        self.assertTrue(verdict(0, read_loader_log(""), False, True))


class Pictures(unittest.TestCase):
    def test_the_whole_frame_is_kept_smaller_not_cut(self):
        self.assertEqual(kept_size(2560, 1440), (1600, 900))
        self.assertEqual(kept_size(1280, 720), (1280, 720))


if __name__ == "__main__":
    unittest.main()

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import ls_wall_kinds as W  # noqa: E402


class Kinds(unittest.TestCase):
    def test_kind_from_the_name(self):
        for name, kind in (("a_wall_brick_x9", "brick"), ("b_corr_0002", "ribbed"), ("mh_stormdrain_wet09", "concrete"), ("c_wall_plaster90", "stucco"),
                           ("d_wood_7", "planks"), ("e_window_wall", None), ("f_concrete_roof", None), ("im_guttering", "metal"), ("zzz", None)):
            self.assertEqual(W.kind_of(name, {}), kind, name)
        self.assertEqual(W.kind_of("f_concrete_roof", {"f_concrete_roof": "concrete"}), "concrete")

    def test_things_that_are_no_walls(self):
        for name, kind in (("x_railtracks_01", "soil"), ("a_roof07", "concrete"), ("y_metroof1", "ribbed"), ("prop_pipes_03", "metal"), ("b_window_0004", "glass"),
                           ("im_doors06", None), ("x_drips_0002", None)):
            self.assertEqual(W.other_kind(name), kind, name)

    def test_only_windows_stay_glass(self):
        seen = {"a_windows_9": "blocks"}
        for name, colour, kind in (("x_stormdrain_wet01", [169, 146, 113], None), ("x_stormdrain_base02", [170, 155, 132], "concrete"), ("x_corr_0002", [116, 122, 124], "ribbed"), ("b_window_02", [180, 180, 180], None),
                                   ("a_windows_9", [186, 181, 176], "blocks"), ("a_windows_9", [60, 60, 60], None), ("im_interiorfake_wall", [60, 50, 40], None),
                                   ("x_tpage_0001", [120, 120, 120], None), ("x_wall_overlay", None, None), ("y_carpark_01", [165, 86, 85], "concrete")):
            self.assertEqual(W.no_window(name, colour, seen), kind, name)

    def test_walls_beside_each_other_differ_and_one_wall_stays_the_same(self):
        mats = [dict(mean=[230, 230, 230])] * 209
        got = {n: W.choose(n, "stucco", W.linear([150, 140, 120]), mats)[1] for n in (f"wall_{i}" for i in range(40))}
        self.assertGreater(len(set(got.values())), 5)
        self.assertEqual(got["wall_3"], W.choose("wall_3", "stucco", W.linear([150, 140, 120]), mats)[1])
        self.assertFalse(set(got.values()) & W.WRONG)

    def test_painted_bricks_are_not_made_red(self):
        mats = [dict(mean=[160, 150, 150])] * 209
        self.assertEqual(W.choose("w", "brick", W.linear([200, 200, 195]), mats)[0], "blocks")
        self.assertEqual(W.choose("w", "brick", W.linear([140, 80, 65]), mats)[0], "brick")

    def wall(self, turn, wide):
        x, z = np.meshgrid(np.arange(6) * wide, np.arange(4) * 2.0)
        p = np.stack([x.ravel() * np.cos(turn) - 13000, x.ravel() * np.sin(turn) + 9000, z.ravel()], 1)
        return p, np.array([q for r in range(3) for c in range(5) for a in [r * 6 + c] for q in ((a, a + 1, a + 7), (a, a + 7, a + 6))])

    def test_a_turned_wall_is_laid_out_level_and_true_to_size(self):
        p, t = self.wall(.6, 2.0)
        uv, done, left = W.laid_out(p, t, np.zeros((len(p), 2)), 3.0)
        self.assertAlmostEqual(done, 60, 3)
        self.assertEqual(left, 0)
        self.assertLessEqual(np.abs(uv).max(), 4)
        self.assertAlmostEqual(abs(uv[1, 0] - uv[0, 0]) * 3, 2.0, 2)       # two metres are two metres
        self.assertAlmostEqual(uv[1, 1], uv[0, 1], 6)                       # and level
        self.assertAlmostEqual(uv[0, 1] - uv[6, 1], 2 / 3, 6)               # upright

    def test_too_long_or_bent_pieces(self):
        p, t = self.wall(0, 8.0)                                             # 40 m: the picture grows
        uv, done, left = W.laid_out(p, t, np.zeros((len(p), 2)), 3.0)
        self.assertAlmostEqual(abs(uv[1, 0] - uv[0, 0]) * 6.0, 8.0, 3)
        p, t = self.wall(0, 80.0)                                            # 400 m: left alone
        old = np.full((len(p), 2), .25)
        self.assertTrue((W.laid_out(p, t, old, 3.0)[0] == old).all())
        p, t = self.wall(0, 2.0)
        p[:, 1] += np.repeat([[0, 0, 0, 1, 2, 3]], 4, 0).ravel()             # a corner in it
        old = np.full((len(p), 2), .25)
        self.assertTrue((W.laid_out(p, t, old, 3.0)[0] == old).all())


if __name__ == "__main__":
    unittest.main()

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import ls_facades as F  # noqa: E402


def facade(n=256, rows=4, cols=5):
    """a light wall with dark windows, and which points are window"""
    rgb, pane = np.full((n, n, 3), (200, 185, 160), 'u1'), np.zeros((n, n), bool)
    for r in range(rows):
        for c in range(cols):
            y, x = int((r + .3) * n / rows), int((c + .3) * n / cols)
            pane[y:y + int(.4 * n / rows), x:x + int(.4 * n / cols)] = True
    rgb[pane] = (25, 30, 38)
    return rgb, pane


def size(t):
    return np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum() / 2


def wall(w, h):
    """a standing rectangle of two triangles with the picture once over it"""
    p = np.array([[0, 0, 0], [w, 0, 0], [w, 0, h], [0, 0, h]], float)
    uv = np.array([[0, 1], [1, 1], [1, 0], [0, 0]], float)
    t = [[0, 1, 2], [0, 2, 3]]
    return p[t], uv[t]


class Facades(unittest.TestCase):
    def sheet(self, rgb, shine=None, seen=None, name="a_tpage_01"):
        d = self.enterContext(tempfile.TemporaryDirectory())
        e = dict(name=name, file=d + "/a.png", shine=None)
        Image.fromarray(rgb).save(e["file"])
        if shine is not None:
            e["shine"] = d + "/s.png"
            Image.fromarray(shine).save(e["shine"])
        return F.Sheet(e, seen)

    def test_bright_shine_is_a_pane_and_a_copy_says_nothing(self):
        rgb, pane = facade()
        shine = np.where(pane[..., None], 220, 30).repeat(3, 2).astype('u1')
        self.assertTrue((F.shine_says(rgb.astype(float), shine.astype(float)) == pane).all())
        self.assertIsNone(F.shine_says(rgb.astype(float), rgb.astype(float)))
        relief = np.full(rgb.shape, (128, 128, 255), float)
        self.assertIsNone(F.shine_says(rgb.astype(float), relief))

    def test_where_a_sheet_gets_its_answer(self):
        rgb, pane = facade()
        self.assertEqual(self.sheet(rgb).how, 'guess')
        self.assertEqual(self.sheet(rgb, name="b_windows_2").how, 'open')
        self.assertEqual(self.sheet(rgb, seen=dict(glass=[[0, 0, 50, 50]])).pane.mean(), .25)
        old = self.sheet(rgb, seen=dict(old=1))
        self.assertTrue(old.how == 'old' and old.sign.all() and not old.pane.any())

    def test_rows_of_windows_are_all_found(self):
        rgb, pane = facade()
        s = self.sheet(rgb, np.where(pane[..., None], 220, 30).repeat(3, 2).astype('u1'))
        xs, ys, what, colours = s.plan(4, 4)
        fields = np.outer(np.diff(ys), np.diff(xs))
        self.assertAlmostEqual(fields[what == F.PANE].sum(), pane.mean(), delta=.02)
        self.assertEqual(len(colours), 1)

    def test_a_facade_is_laid_out_and_not_cut(self):
        rgb, pane = facade()
        s = self.sheet(rgb, np.where(pane[..., None], 220, 30).repeat(3, 2).astype('u1'))
        t, uv = wall(20, 16)
        J, ok = F.slopes(t, uv)
        of, face = F.surfaces(t, J, uv[:, 0], np.zeros(2, int))
        self.assertTrue(ok.all() and len(set(of)) == 1)
        base, over, colours, parts = F.cut_up(t, face, J, uv, s, 320., .02, .18)
        self.assertEqual(sum(len(q) for q, _ in over.values()) <= 2 * 20, True)
        laid, _ = over[F.PANE if base != F.PANE else F.WALL]
        self.assertTrue(np.allclose(laid[..., 1], -.02) or np.allclose(laid[..., 1], .02))
        self.assertTrue(np.allclose(np.sign(laid[0, 0, 1]), np.sign(face[0, 1])))
        self.assertAlmostEqual(parts[F.PANE] / 320, pane.mean(), delta=.02)
        if base != F.PANE:
            self.assertAlmostEqual(size(laid) / 320, pane.mean(), delta=.02)

    def test_signs_keep_their_old_coordinates(self):
        rgb, _ = facade()
        s = self.sheet(rgb, seen=dict(glass=[], sign=[[25, 25, 75, 50]]))
        t, uv = wall(8, 8)
        J, _ = F.slopes(t, uv)
        _, face = F.surfaces(t, J, uv[:, 0], np.zeros(2, int))
        _, over, _, _ = F.cut_up(t, face, J, uv, s, 64., .02, .18)
        at, old = over[F.SIGN]
        self.assertTrue(np.allclose(old[..., 0], at[..., 0] / 8, atol=1e-6) and np.allclose(old[..., 1], 1 - at[..., 2] / 8, atol=1e-6))
        self.assertAlmostEqual(size(at), 8., delta=.5)

    def test_neighbours_join_only_where_the_picture_runs_on(self):
        t, uv = wall(4, 4)
        J, _ = F.slopes(t, uv)
        self.assertEqual(len(set(F.surfaces(t, J, uv[:, 0], np.zeros(2, int))[0])), 1)
        moved = uv.copy()
        moved[1] += .3
        self.assertEqual(len(set(F.surfaces(t, J, moved[:, 0], np.zeros(2, int))[0])), 2)

    def test_strips_cover_exactly_their_fields(self):
        what = np.random.default_rng(4).integers(0, 2, (9, 12))
        for k in (0, 1):
            on = np.zeros(what.shape, bool)
            for a, b, c, d in F.strips(what, k):
                on[b:d, a:c] = True
            self.assertTrue((on == (what == k)).all())

    def test_rectangles_end_at_the_edge_of_the_surface(self):
        t = np.array([[[0, 0], [1, 0], [0, 1]]], float)
        got = F.inside([(0, 0, 1, 1, 7)], t)
        self.assertAlmostEqual(sum(F.area2(q) for q, _ in got), .5)

    def test_few_parts_lose_the_least_colour(self):
        entries = [('stucco', (.5, .5, .5), 100.), ('stucco', (.52, .5, .5), 50.), ('brick', (.3, .08, .05), 80.)]
        to, left = F.merged(entries, 2)
        self.assertEqual(to[0], to[1])
        self.assertNotEqual(to[0], to[2])
        self.assertEqual(left[int(to[2])][0], 'brick')
        self.assertEqual(len(F.merged(entries, 1)[1]), 1)

    def test_points_find_their_old_triangle(self):
        small, big = wall(1, 1)[0], wall(90, 60)[0] + [0, 5, 0]
        t = np.concatenate([small, big])
        at = np.array([[.7, 0, .2], [.2, .01, .7], [80, 5, 10], [10, 5, 50], [10, 3, 50]])
        self.assertEqual(F.lies_on(t, at, .035).tolist(), [0, 1, 2, 3, -1])

    def test_a_mesh_of_slivers_is_left_out(self):
        self.assertEqual(F.halves((np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 2)), np.zeros((0, 3), int))), [])

    def test_a_number_inside_a_list_is_no_address(self):
        self.assertEqual(F.within([0, 256, 300, 512, 900], [(256, 500), (512, 800)]).tolist(), [False, False, True, False, False])

    def test_bars_belong_to_the_window(self):
        on = np.zeros((40, 40), bool)
        on[10:30, 5:18] = on[10:30, 20:33] = True
        got = F.closed(on, 6, 6)
        self.assertTrue(got[12:28, 18:20].all() and not got[:5].any() and not got[:, 37:].any())


if __name__ == "__main__":
    unittest.main()

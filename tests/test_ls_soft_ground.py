import itertools
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import ls_soft_ground as G  # noqa: E402


class Soils(unittest.TestCase):
    def test_names(self):
        self.assertEqual(G.soil_of('x_lushgrass1', (80, 100, 60)), 'green')
        self.assertEqual(G.soil_of('x_lushgrass1', (120, 100, 60)), 'dry')
        self.assertEqual([G.soil_of(n) for n in ('a_mntridge006', 'a_peakscree_01', 'a_bchsand_03', 'a_road_0004', 'farm_irrigation_01', None)], ['dirt', 'stone', 'sand', None, None, None])

    def test_palette_keeps_the_four_largest(self):
        use, to = G.palette(dict(green=5, dry=4, dirt=3, stone=2, sand=0, tarmac=1, concrete=0))
        self.assertEqual(use, ('green', 'dry', 'dirt', 'stone'))
        self.assertEqual((to['sand'], to['tarmac']), (2, 3))
        for four in itertools.combinations(G.SOILS, 4):
            use, to = G.palette({s: s in four for s in G.SOILS})
            self.assertEqual(use, four)
            self.assertEqual(set(to), set(G.SOILS))

    def test_shares_as_bytes(self):
        b = G.by_bytes(np.vstack([np.eye(4), [[1, 1, 1, 0]], [[.2, .3, .1, .4]]]))
        self.assertEqual(b[:4].tolist(), (np.eye(4, dtype=int) * 255).tolist())
        self.assertTrue((b.astype(int).sum(1) == 255).all())

    def test_shared_files(self):
        r = np.random.default_rng(1)
        p = [(f'p{i}', int(r.integers(1, 10 ** 6)), float(r.integers(0, 9000)), float(r.integers(0, 9000))) for i in range(500)]
        w = G.shared(p, 200)
        n = np.unique(list(w.values()), return_counts=True)[1]
        self.assertEqual((len(w), n.max() <= 16), (300, True))
        self.assertLessEqual(len(n), 20)
        size = {q[0]: q[1] for q in p}
        self.assertLessEqual(max(size[k] for k in w), min(size[k] for k in size if k not in w))
        self.assertEqual(G.shared(p, 500), {})

    def test_part_of(self):
        old = np.array([[[0, 0, 0], [8, 0, 0], [0, 8, 0]], [[20, 0, 0], [28, 0, 0], [20, 8, 0]]], float)
        f, goes = G.Finder(old), np.array([True, False])
        small = np.array([[1, 1, 0], [2, 1, 0], [1, 2, 0]], float)
        t = np.stack([small, small + [0, 0, .04], small + [20, 0, 0], small + [5.4, 0, 0]])
        self.assertEqual(G.part_of(t, f, goes).tolist(), [True, False, False, False])

    def test_no_piece_needs_more_than_four_kinds(self):
        p = np.zeros((9, 9 + G.K))
        p[:, :2] = [[i % 3, i // 3] for i in range(9)]
        for i, soil in enumerate(('green', 'dry', 'dirt', 'stone', 'sand', 'crag', 'concrete', 'tarmac', 'concrete')):
            p[i, 6 + G.SOILS.index(soil)] = 1
        t = np.array([[0, 1, 3], [1, 4, 3], [1, 2, 4], [3, 4, 6], [4, 7, 6], [4, 5, 7], [5, 8, 7]])
        for most in (6, 1):
            q, got = G.by_kind(p, t, None, most)
            self.assertEqual(sorted(map(tuple, np.concatenate(got).tolist())), sorted(map(tuple, t.tolist())))
            for part in got:
                self.assertLessEqual((q[:, 6:6 + G.K][part].sum((0, 1)) > 0).sum(), 4)
            self.assertTrue(np.allclose(q[:, 6:6 + G.K].sum(1), 1))
        self.assertEqual(len(G.by_kind(p, t[:1])[1]), 1)
        self.assertEqual(G.by_kind(p, t[:0])[1], [])

    def test_both_sides_of_an_edge_show_the_same(self):
        rng = np.random.default_rng(8)
        n = 40
        x, y = np.meshgrid(np.arange(n), np.arange(n))
        p = np.zeros((n * n, 9 + G.K))
        p[:, 0], p[:, 1], p[:, 5] = x.ravel(), y.ravel(), 1
        p[:, 6:6 + G.K] = rng.dirichlet(np.full(G.K, .15), n * n)
        q = (np.arange(n - 1)[:, None] * n + np.arange(n - 1)).ravel()
        t = np.concatenate([np.c_[q, q + 1, q + n], np.c_[q + 1, q + n + 1, q + n]])
        left = p[t][:, :, 0].mean(1) < 20
        edge = np.isin(np.arange(n * n), t[left]) & np.isin(np.arange(n * n), t[~left])
        self.assertGreater(edge.sum(), 30)
        a, b = (G.by_kind(p, t[s], edge) for s in (left, ~left))
        for w, got in (a, b):
            for part in got:
                self.assertLessEqual((w[:, 6:6 + G.K][part].sum((0, 1)) > 0).sum(), 4)
        self.assertEqual(sum(len(v) for _, g in (a, b) for v in g), len(t))
        off = np.abs(a[0][edge, 6:6 + G.K] - b[0][edge, 6:6 + G.K]).sum(1)
        self.assertLess((off > 1e-9).mean(), .2, 'random soils everywhere, far worse than any place of the map')

    def test_an_edge_does_not_cost_a_cell_its_own_ground(self):
        rng = np.random.default_rng(8)
        p = np.zeros((900, 9 + G.K))
        x, y = np.meshgrid(np.arange(30), np.arange(30))
        p[:, 0], p[:, 1], p[:, 5] = x.ravel(), y.ravel(), 1
        p[:, 6:6 + G.K] = rng.dirichlet(np.full(G.K, .15), 900)
        q = (np.arange(29)[:, None] * 30 + np.arange(29)).ravel()
        t = np.concatenate([np.c_[q, q + 1, q + 30], np.c_[q + 1, q + 31, q + 30]])
        off = lambda a: np.abs(a[0][:, 6:6 + G.K] - p[:, 6:6 + G.K]).sum(1)[t].mean() / 2
        self.assertLessEqual(off(G.with_edge(p, t, p[:, 0] == 0)), off(G.by_kind(p, t)) + G.COST + 1e-9)

    def test_only_what_can_lie_at_a_place(self):
        rng = np.random.default_rng(3)
        t = rng.random((3000, 1, 3)) * [90, 90, 6] + rng.random((3000, 3, 3)) * 7
        p = rng.random((60, 3)) * [30, 90, 6] + [40, 0, 2]
        few = G.over_places(t, p)
        self.assertLess(len(few), len(t))
        a, b = G.Finder(t, 2.0).on(p, .35), G.Finder(few, 2.0).on(p, .35)
        self.assertTrue(((a[0] >= 0) == (b[0] >= 0)).all())
        self.assertTrue((a[0] >= 0).any())
        self.assertEqual(len(G.over_places(t, p[:0])), 0)

    def test_a_trace_takes_no_place(self):
        n = 400
        p = np.zeros((3 * n, 9 + G.K))
        p[:, :2] = np.random.default_rng(1).random((3 * n, 2)) * 9
        p[:, 6 + G.SOILS.index('dry')] = 1
        p[:, [6 + G.SOILS.index(s) for s in ('dirt', 'sand', 'stone', 'concrete')]] = .015
        p[:3, 6:6 + G.K] = 0
        p[:3, 6 + G.SOILS.index('scree')] = 1
        q, got = G.by_kind(p, np.arange(3 * n).reshape(-1, 3))
        self.assertIn('scree', G.palette(dict(zip(G.SOILS, q[:, 6:6 + G.K].sum(0))))[0])
        self.assertEqual(len(got), 1)

    def test_rock_has_kinds_of_its_own(self):
        self.assertEqual([G.layer_soil(n) for n in ('rsd_ah_cliffrock_002', 'cs_sl_rsn_canyon_rock_07', 'cs_rsl_aa_blastedrock_01', 'og_erodedrock02', 'cs_rsn_sl_earthbank_0002', 'im_grass13')],
                         ['crag', 'strata', 'scree', 'crag', 'dirt', 'dry'])

    def test_tint(self):
        m = np.eye(4)[:, :3] * 0 + .3
        same, dark, bright = G.tint(np.array([[.3, .3, .3], [.03, .03, .03], [.9, .9, .9]]), np.tile([1., 0, 0, 0], (3, 1)), m)
        self.assertEqual(same.tolist(), [255] * 3)
        self.assertEqual(bright.tolist(), [255] * 3)
        self.assertTrue((dark < 90).all() and (dark > 70).all())

    def test_layers(self):
        self.assertEqual([G.layer_soil(n) for n in ('dc_gravel_road02', 'x_agrtarmactrack3', 'x_road_0004', 'x_mntridge006', 'im_concrete25_dark', 'im_forestfloor_03ag', 'cs_cm_river_rck_dark02', 'x_railroad_01', 'im_wall_concrete32')],
                         ['stone', 'tarmac', 'tarmac', 'dirt', 'concrete', 'dry', 'stone', None, None])

    def test_drains_creeks_and_concrete_roads_blend(self):
        self.assertEqual([G.layer_soil(n) for n in ('mh_stormdrainbase03', 'cs_rsn_sl_freeway1_0006b', 'cs_rsn_sl_descreak_0001', 'cs_rsn_sl_drtrak_drk', 'dh_ch02_hedge01', 'rsl_vc_wall_plaster03')],
                         ['concrete', 'concrete', 'dry', 'dirt', None, None])

    def test_worked_earth_only_as_overlay(self):
        self.assertIsNone(G.soil_of('farm_irrigation_01'))
        self.assertEqual([G.overlay_soil(n) for n in ('farm_irrigation_01', 'a_road_0004', 'x_dirttrack1')], ['dirt', None, 'dirt'])

    def test_shares(self):
        c = np.array([[0, 0, 0, 0], [0, 0, 255, 0], [0, 255, 0, 0], [0, 255, 255, 0]], np.uint8)
        np.testing.assert_allclose(G.shares(c), np.eye(4))
        b = G.by_bytes(np.array([[1, 1, 1, 0], [.5, .2, .2, .1]]))
        self.assertTrue((b.astype(int).sum(1) == 255).all())


class Shapes(unittest.TestCase):
    P = np.array([[0, 0, 0], [20, 0, 0], [20, 12, 0], [0, 12, 0]], float)
    T = np.array([[0, 1, 2], [0, 2, 3]])

    def area(self, p, t):
        return np.cross(p[t[:, 1], :3] - p[t[:, 0], :3], p[t[:, 2], :3] - p[t[:, 0], :3])[:, 2] / 2

    def test_cutting_opens_no_cracks(self):
        p, t = G.cut_long(self.P, self.T, np.array([5., 1.8, 5., 5.]))
        a = self.area(p, t)
        self.assertGreater(a.min(), 0)                             # none is turned over
        self.assertAlmostEqual(a.sum(), 240)
        e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1)
        u, n = np.unique(e, axis=0, return_counts=True)
        rim = p[u[n == 1]]
        self.assertAlmostEqual(np.linalg.norm(rim[:, 0] - rim[:, 1], axis=1).sum(), 64)      # sides used once are the outline alone

    def test_steep_ground_is_seen_from_its_side(self):
        p = np.array([[0, 0, 0], [4, 0, 0], [4, 4, 0], [0, 4, 0], [4, 0, 9], [4, 4, 9]], float)
        t = np.array([[0, 1, 2], [0, 2, 3], [1, 5, 2], [1, 4, 5]])
        q, k, uv = G.laid(p, t)
        self.assertEqual(len(k), 4)
        for a in k:
            e, f = q[a[1:], :3] - q[a[0], :3], uv[a[1:]] - uv[a[0]]
            self.assertGreater(abs(np.linalg.det(f)) / np.linalg.norm(np.cross(*e)), .5)        # no picture is drawn out

    def test_weld(self):
        p = np.concatenate([self.P, self.P[[1, 2]] + .001])
        q, t = G.weld(p, np.array([[0, 1, 2], [0, 2, 3], [0, 4, 5]]))
        self.assertEqual((len(q), len(t)), (4, 2))

    def test_finder(self):
        f = G.Finder(np.array([[[0, 0, 0], [30, 0, 0], [0, 30, 0]], [[0, 0, 1], [1, 0, 1], [0, 1, 1]]], float))
        self.assertEqual(f.on(np.array([[5, 5, .01], [.2, .2, 1.], [20, 20, 0], [5, 5, .5]]))[0].tolist(), [0, 1, -1, -1])

    def test_rim_runs_onto_the_land(self):
        p, t = G.cut_long(self.P + [0, 0, 1.], self.T, np.full(4, 3.))
        keep = p[t][:, :, 0].mean(1) < 10
        p = np.c_[p, np.tile([0, 0, 1.], (len(p), 1))]
        q, k = G.rim(p.copy(), t, keep, np.zeros(len(p)))
        edge = np.isin(np.arange(len(p)), t[~keep]) & np.isin(np.arange(len(p)), t[keep])
        np.testing.assert_allclose(q[edge, 2], -.12)
        self.assertEqual(len(k), keep.sum())
        p[:, 3:6] = [.9, 0, .43]                                    # at a cliff nothing is moved
        np.testing.assert_allclose(G.rim(p.copy(), t, keep, np.zeros(len(p)))[0], p)

    def test_overlay_is_mixed_in(self):
        p = np.zeros((2, 9 + G.K))
        p[1, 0], p[:, 6] = 10, 1
        over = [(np.array([[0, 0, 0, .75]]), 2, (1, 1, 1))]
        q = G.mixed_in(p, over)
        np.testing.assert_allclose(q[:, 6:9], [[.25, 0, .75], [1, 0, 0]])


if __name__ == '__main__':
    unittest.main()

import collections
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import ls_far_roads as R  # noqa: E402


def sheet(x0, y0, x1, y1, z):
    a, b, c, d = (x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)
    return np.array([[a, b, c], [a, c, d]], float)


class FarRoads(unittest.TestCase):
    def test_names(self):
        for n, k in (("im_freeway_road010c", "road"), ("cs_rsn_sl_railtracks_01", "road"), ("im_roadmarkings05_a", None), ("cs_rsn_sl_agrdirttrack1", None),
                     ("im_freeway_barrier006", None), ("am_ap_concreteslabs_dark", "paved"), ("im_wall_concrete31", None), ("im_roof04", None)):
            self.assertEqual(R.kind_of(n), k, n)
        self.assertEqual(R.kind_of_part({("a", "im_road_004"): 6., ("b", "im_grass01"): 3.}), "road")
        self.assertIsNone(R.kind_of_part({("a", "im_road_004"): 3., ("b", "im_grass01"): 6.}))
        self.assertIsNone(R.kind_of_part({}))

    def test_heights_finds_every_surface_over_a_point(self):
        t = np.concatenate([sheet(0, 0, 100, 40, 5), sheet(10, 10, 12, 12, 9), sheet(-30, -30, -20, -20, 1)])
        who, tri, z = R.heights(t, np.array([[11.2, 11.1, 0], [50., 3, 0], [-25.3, -25, 0], [200., 0, 0]]))
        self.assertEqual(sorted(zip(who.tolist(), np.round(z, 6).tolist())), [(0, 5.), (0, 9.), (1, 5.), (2, 1.)])

    def test_what_is_shown_already_is_not_taken_again(self):
        far = sheet(0, 0, 50, 50, 10)
        t = np.concatenate([sheet(5, 5, 20, 20, 10.1), sheet(5, 5, 20, 20, 12), sheet(60, 5, 70, 20, 10)])
        self.assertEqual(R.shown_already(t, far).tolist(), [True, True, False, False, False, False])
        self.assertFalse(R.shown_already(t, np.zeros((0, 3, 3))).any())

    def test_the_lower_of_two_close_ones_goes_and_one_of_twins_stays(self):
        t = np.concatenate([sheet(0, 0, 50, 50, 10), sheet(5, 5, 20, 20, 10.05), sheet(20, 20, 30, 30, 9.95), sheet(60, 0, 70, 9, 1), sheet(60, 0, 70, 9, 1), sheet(0, 0, 50, 50, 14)])
        self.assertEqual(R.covered(t).tolist(), [False] * 4 + [True] * 2 + [False] * 2 + [True] * 2 + [False] * 2)

    def test_a_patch_on_a_road_goes(self):
        t = np.concatenate([sheet(0, 0, 50, 50, 10), sheet(5, 15, 12, 20, 10.03), sheet(40, 5, 60, 20, 10.03), sheet(5, 5, 20, 20, 11)])
        self.assertEqual(R.lying_on(t).tolist(), [False] * 2 + [True] * 2 + [False] * 4)

    def test_patches(self):
        m = R.patches(np.concatenate([sheet(0, 0, 5, 5, 0), sheet(5, 0, 9, 5, 0), sheet(20, 0, 25, 5, 0)]))
        self.assertEqual(len(set(m.tolist())), 2)
        self.assertEqual(len(set(m[:4].tolist())), 1)

    def test_land_between_its_points(self):
        R.LAND = np.array([[0., 2], [4, 6]]), 100, 200
        self.assertAlmostEqual(float(R.land(np.array([100.5, 200.5, 9.]))), 3.)

    def test_the_largest_get_room_first(self):
        small, big, mid = (("k", sheet(0, 0, w, w, 0)) for w in (1, 9, 5))
        plan, left = R.shared_out([small, big, mid], {"a": 1, "b": 1})
        self.assertEqual(sorted(len(v) for v in plan.values()), [1, 1])
        self.assertIs(left[0], small)

    def test_a_lone_triangle_becomes_two(self):
        t = sheet(0, 0, 4, 4, 1)
        self.assertIs(R.two(t, t)[0], t)
        a, b = R.two(t[:1], t[:1])
        self.assertEqual(len(a), 2)
        self.assertAlmostEqual(R.area_of(a).sum(), 8)

    def test_neighbours_and_cells(self):
        self.assertIn("m1_02", R.around("00_01"))
        self.assertEqual(len(set(R.around("m32_m54"))), 9)
        c = R.cells_of([dict(name=n) for n in ("lse_m32_m54_00", "lse_m32_m54_01", "lsh_m32_m54_0", "lsc_1_2_00")])
        self.assertEqual((len(c["near"]["m32_m54"]), len(c["far"]["m32_m54"]), len(c["near"])), (2, 1, 1))

    def test_a_filled_slot_loses_its_table_of_tints_only(self):
        class File:
            sys = bytearray(0x200)

            def sp(self, at):
                v = struct.unpack_from("<Q", self.sys, at)[0]
                return v - 0x50000000 if v else None
        r = File()
        for at, v in ((16, 0x80), (32, 0xC0), (0x80, 0x140), (0x88, 0x160), (0x90, 0x180)):    # a material at 0: its picture list and what the list means
            struct.pack_into("<Q", r.sys, at, 0x50000000 + v)
        r.sys[0xC4] = 4
        for k, (name, w) in enumerate(((R.L.DIFFUSE, 0), (R.L.TINT, 1 << 2), (R.L.BUMP, 2 << 2), (R.L.TINT, 2 << 2 | 1))):      # the last is no picture
            struct.pack_into("<2I", r.sys, 0xC8 + 8 * k, name, w)
        self.assertEqual(R.tint(r, 0), [0x88])
        R.untinted(r, 0)
        self.assertEqual([r.sp(0x80 + 8 * k) for k in range(3)], [0x140, None, 0x180])
        self.assertEqual(R.tint(r, 0), [])
        R.untinted(r, 0)                                        # once more changes nothing
        self.assertEqual(r.sp(0x80), 0x140)

    def test_far_pieces_may_come_from_elsewhere(self):
        with tempfile.TemporaryDirectory() as t:
            (Path(t) / "lsh_1_1_0.zdd").write_bytes(b"x")
            R.A = dict(pieces="now", far_from=t)
            self.addCleanup(lambda: setattr(R, "A", None))
            self.assertEqual(R.far_path("lsh_1_1_0"), f"{t}/lsh_1_1_0.zdd")
            self.assertEqual(R.far_path("lsh_1_1_1"), "now/lsh_1_1_1.zdd")
            R.A = dict(pieces="now")
            self.assertEqual(R.far_path("lsh_1_1_0"), "now/lsh_1_1_0.zdd")

    def test_far_corners_stay_in_their_clusters(self):
        class Plain:                                            # the usual writer: counts to 128 m only
            @staticmethod
            def index_buffer(m):
                self.assertLess(np.abs(m.p).max(), 128)
                mid = np.floor((m.p.min(0) + m.p.max(0)) / 2 * 16).astype(int)
                reach = np.linalg.norm(m.p - (mid + .5) / 16, axis=1).max() + .1
                c = (mid + 2048).tolist()
                head = np.array([0x80000001, 1, 3, int(np.array(reach, "<f2").view("<u2")) << 16 | 2, 0, c[0] | c[1] << 12, c[2]], "<u4")
                return head.tobytes() + bytes(12), 1, 1, 3
        old, R.J.DW = R.J.DW, Plain
        self.addCleanup(lambda: setattr(R.J, "DW", old))
        p = np.array([[150., 200, 3], [170, 200, 3], [150, 230, 4]])
        ib, *_ = R.Writer().index_buffer(R.L.NMesh(p, p, p[:, :2], np.array([[0, 1, 2]])))
        mid, reach, k = R.K.clusters(np.frombuffer(ib, "<u4", 4, 12).reshape(1, 4))
        self.assertGreaterEqual(reach[0], np.linalg.norm(p - mid[0], axis=1).max())
        self.assertEqual(k[0], 1)
        self.assertEqual(collections.Counter(len(ib) % 4 for _ in "a"), {0: 1})


if __name__ == "__main__":
    unittest.main()

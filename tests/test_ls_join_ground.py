import struct
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import ls_join_far as J  # noqa: E402
import ls_join_ground as K  # noqa: E402
import test_ls_join_far as T  # noqa: E402


def tile(name, x, y, **more):
    return dict(dict(name=name, x=x, y=y, z=0., stream=7000., solid=0, low=-50., visual_hash64="0x0"), **more)


def four(x=0, y=0, n=0):
    return [tile(f"lsland_f{n + i:02d}_{j:02d}", x + 512. * i, y + 512. * j) for i in (0, 1) for j in (0, 1)]


def ground(at):
    """a file with one far tile: a triangle at `at`, its root first"""
    r = J.resource_of(T.made("t", [(5, [at])]))
    begin = J.roots(r)[T.joaat("t_0")]
    S = bytearray(r.sys)
    S += bytes(-len(S) % 16)
    page, name = len(S), len(S) + 16
    S += bytes(16) + b"old name" + bytes(8)
    root = bytearray(S[begin:begin + 0xE0])                     # the first 256 bytes of such a file are only its table
    struct.pack_into("<Q", root, 8, J.S0 + page)
    struct.pack_into("<Q", root, 0xA8, J.S0 + name)
    struct.pack_into("<Q", root, 0xD0, 0)
    S[:0xE0] = root
    shader = r.sp(r.sp(r.sp(begin + 16) + 16))
    struct.pack_into("<Q", S, shader + 8, J.S0 + len(S))       # its numbers, other ones for each tile
    struct.pack_into("<H", S, shader + 0x3A, 16)
    S += struct.pack("<4f", *at, 1)
    return J.packed(S, r.gfx)


class Ground(unittest.TestCase):
    def setUp(self):
        T.NAMES.clear()
        old = J.DW, J.ZDR
        self.addCleanup(lambda: (setattr(J, "DW", old[0]), setattr(J, "ZDR", old[1])))
        J.DW = types.SimpleNamespace(fnv64=lambda b: 0, texture_records=lambda r, h: {})
        J.ZDR = types.SimpleNamespace(Resource=T.Resource, Drawable=T.Drawable)

    def test_only_whole_fours_of_far_ground(self):
        props = four() + four(1024, 0, 4)[:3] + [tile("lsland_d00_00", 0., 0., solid=1), tile("lsland_h100_12", 0., 2048.)]
        self.assertEqual({k: [p["name"] for p in v] for k, v in K.fours(props).items()}, {"lsland_w00_00": [p["name"] for p in four()]})
        self.assertEqual(K.fours([tile("lsland_w00_00", 256., 256.)]), {})
        with self.assertRaises(ValueError):
            K.fours(four() + [tile("lsland_f09_09", 100., 0.)])

    def test_list_has_one_for_four_and_nothing_goes_earlier(self):
        near = tile("lsland_d00_00", 0., 0., solid=1, stream=600.)
        props = [near] + four()
        out = K.new_list(props, K.fours(props), {"lsland_w00_00": ("lsland_w00_00", [256., 256., 0.], [-512, -512, -7.5])}, lambda n: 7)
        self.assertEqual(out[0], near)
        self.assertEqual([(p["name"], p["x"], p["y"], p["low"], p["visual_hash64"]) for p in out[1:]], [("lsland_w00_00", 256., 256., -7.5, "0x0000000000000007")])
        for a in np.linspace(0, 6.28, 50):                      # wherever one of the four was seen, the whole is
            for p in four():
                x, y = p["x"] + 7000 * np.cos(a), p["y"] + 7000 * np.sin(a)
                self.assertLessEqual(np.hypot(x - 256, y - 256), out[1]["stream"])

    def test_clusters_farther_out_get_coarser_steps_and_still_hold(self):
        rng = np.random.default_rng(1)
        k, cell = rng.integers(0, 3, 200), rng.integers(0, 4096, (200, 3))
        reach = np.asarray(rng.uniform(1, 90, 200), "<f2")
        table = np.stack([reach.view("<u2").astype("<u4") << 16 | 5, np.arange(200), cell[:, 0] | cell[:, 1] << 12 | k << 28, cell[:, 2]], 1).astype("<u4")
        by = np.array([-256., 256., 0.])
        new = K.shifted(table, by)
        (a, ra, ka), (b, rb, kb) = K.clusters(table), K.clusters(new)
        self.assertTrue((rb + 1e-9 >= ra + np.linalg.norm(a + by - b, axis=1)).all())
        self.assertTrue((kb >= ka).all() and (kb > ka).any())
        same = ((a + by + 128 * 2. ** ka[:, None]) >= 0).all(1) & ((a + by) < 128 * 2. ** ka[:, None]).all(1)
        self.assertTrue(np.array_equal(ra[same], rb[same]) and np.allclose((a + by)[same], b[same]))
        self.assertTrue(np.array_equal(new[:, 1], table[:, 1]) and np.array_equal(new[:, 0] & 0xFFFF, table[:, 0] & 0xFFFF))

    def test_one_file_with_everything_where_it_was(self):
        raws = [ground((i, 2 * i, 3)) for i in range(4)]
        places = [(p["x"], p["y"], 0.) for p in four()]
        new, at, lo, hi = K.join(raws, places, "lsland_w00_00")
        self.assertEqual(at, [256., 256., 0.])
        self.assertLess(K.compare(raws, places, new, at), 1e-4)
        r = J.resource_of(new)
        d, m, parts = K.parts_of(r, 0, at, 0)
        self.assertEqual(len(parts), 4)
        self.assertTrue(np.allclose(d.bmin, (-256, -256, 3)))
        name = r.sp(0xA8)
        self.assertEqual(bytes(r.sys[name:name + 14]), b"lsland_w00_00\0")
        self.assertGreater(K.compare(raws, places, new, np.add(at, (1, 0, 0))), .9)
        with self.assertRaises(ValueError):
            K.compare(raws[::-1], places, new, at)

    def test_ground_with_collision_is_refused(self):
        raw = bytearray(ground((0, 0, 0)))
        struct.pack_into("<Q", raw, 16 + 0x90, J.S0 + 0x40)
        with self.assertRaises(ValueError):
            K.one_file([bytes(raw)])

    def test_placing_keeps_the_old_ones(self):
        d = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for n in ("stream", "old/new"):
            (d / n).mkdir(parents=True)
        a = dict(stream=str(d / "stream"), list=str(d / "l.json"))
        for p, t in (("l.json", "list"), ("stream/ls_land.ztyp", "types"), ("stream/a.zdr", "a"), ("old/new/l.json", "list 2"), ("old/new/ls_land.ztyp", "types 2"), ("old/new/w.zdr", "w")):
            (d / p).write_text(t)
        K.place(a, str(d / "old"), str(d / "old/new"), ["a.zdr"])
        self.assertEqual(sorted(p.name for p in (d / "stream").iterdir()), ["ls_land.ztyp", "w.zdr"])
        self.assertEqual([(d / p).read_text() for p in ("l.json", "old/l.json", "stream/ls_land.ztyp", "old/ls_land.ztyp", "old/a.zdr")], ["list 2", "list", "types 2", "types", "a"])


if __name__ == "__main__":
    unittest.main()

import struct
import sys
import types
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import ls_join_far as J  # noqa: E402

S0, G0 = J.S0, J.G0
NS = types.SimpleNamespace


class Resource:
    def __init__(self, data, size):
        self.sys, self.gfx = bytearray(data[:size]), bytearray(data[size:])

    def sp(self, at):
        v = struct.unpack_from("<Q", self.sys, at)[0]
        return v - S0 if S0 <= v < S0 + len(self.sys) else None


class Drawable:
    """reads as much of a drawable as the tool asks for"""

    def __init__(self, r, at=0):
        S = r.sys
        u8 = lambda o: struct.unpack_from("<Q", S, o)[0]
        self.group, self.shader_count = r.sp(at + 16), 0
        self.shader_count = struct.unpack_from("<H", S, self.group + 24)[0]
        self.radius = struct.unpack_from("<f", S, at + 44)[0]
        self.bmin, self.bmax = struct.unpack_from("<3f", S, at + 48), struct.unpack_from("<3f", S, at + 64)
        m = r.sp(r.sp(at + 80))
        n = struct.unpack_from("<H", S, m + 16)[0]
        rows = []
        for i in range(n):
            g = r.sp(r.sp(m + 8) + 8 * i)
            v, desc = r.sp(g + 8), r.sp(g + 64)
            b, f = r.sp(desc), r.sp(v + 64)
            buf = lambda o, step: NS(count=struct.unpack_from("<I", S, o + 8)[0], stride=step, data=u8(o + 24) - G0)
            rows.append(NS(at=g, vb_at=v, ib_at=b, desc=desc, format=f, flags=struct.unpack_from("<I", S, f + 0x138)[0],
                           vb=buf(v, 4), ib=buf(b, 4), vertices=3, slots=[(0, 128, 8, 0)]))
        self.lods = [[NS(at=m, geometries=rows, shaders=struct.unpack_from(f"<{n}H", S, r.sp(m + 32)))], None, None, None]


def points(p, lo, step):
    """packed corners: z and y in 24 bits, x in 16"""
    head = bytearray(128)
    struct.pack_into("<3fI3f", head, 96, *lo[::-1], 0, *step[::-1])
    q = np.round((p - lo) / step).astype("u8")
    x, y, z = q.T
    return bytes(head) + (y & 0xFF | z << 8 | (y >> 8) << 32 | x << 48).astype("<u8").tobytes()


def index(p, t):
    mid = np.floor((p.min(0) + p.max(0)) / 2 * 16).astype(int)
    reach = np.linalg.norm(p - (mid + .5) / 16, axis=1).max() + .2
    c = (mid + 2048).tolist()
    out = struct.pack("<3I", 0x80000001, len(t), len(p))
    out += struct.pack("<4I", len(p) - 1 | len(t) - 1 << 7 | int(np.array(reach, "<f2").view("<u2")) << 16, 0, c[0] | c[1] << 12, c[2])
    out += b"".join(struct.pack("<I", a | b << 7 | d << 14) for a, b, d in t) + np.arange(len(p), dtype="<u2").tobytes()
    return out + bytes(-len(out) % 4)


NAMES = {}


def joaat(name):
    return NAMES.setdefault(name, 1000 - 7 * len(NAMES))


def made(tile, pieces):
    """a file with one drawable a piece. pieces: [(table of tints, [corner of a small triangle or None: nothing to see, ...])]"""
    S, G = bytearray(0x100), bytearray()

    def put(data):
        S.extend(bytes(-len(S) % 16))
        S.extend(data)
        return S0 + len(S) - len(data)

    def big(data):
        G.extend(bytes(-len(G) % 256))
        G.extend(data)
        return G0 + len(G) - len(data)
    Q = lambda *v: struct.pack(f"<{len(v)}Q", *v)
    found = {}
    for k, (tint, parts) in enumerate(pieces):
        geoms, shaders, boxes, blocks = [], [], [], b""
        for i, at in enumerate(parts):
            p = np.array([[0, 0, 0], [0, 0, 0], [0, 0, 0]] if at is None else [at, np.add(at, (1, 0, 0)), np.add(at, (0, 2, 3))], float)
            v, t = points(p, p.min(0), np.array([1 / 64] * 3)), index(p, [(0, 1, 2)])
            layout = put(bytes(0x138) + struct.pack("<I", 3 << 10 | 2 << 4 | 1))
            vb = put(Q(0) + struct.pack("<II", len(v) // 4, 0) + Q(0, big(v), 0, 0, 0, 0, layout))
            ib = put(Q(0) + struct.pack("<II", len(t) // 4, 0) + Q(0, big(t)))
            desc = put(Q(ib) + struct.pack("<II", 1 | 1 << 16, 3 << 8))
            geoms.append(put(Q(0, vb, 0, 0, 0, 0, 0, 0, desc)))
            shader = bytearray(0x40)
            shader[0x3C] = 1 if at is not None else 8
            struct.pack_into("<I", shader, 0, 100 * k + i)
            shaders.append(put(shader))
            boxes.append((p.min(0), p.max(0)))
            blocks += struct.pack("<20f", *p.mean(0), *range(17))
        n = len(parts)
        box = lambda a, b: struct.pack("<8f", *a, a[0], *b, b[0])
        lo, hi = np.min([b[0] for b in boxes], 0), np.max([b[1] for b in boxes], 0)
        table = put(Q(0) + struct.pack("<II", 4, 4) + Q(0, big(bytes([tint] * 16))))
        group = put(Q(0, 0, put(Q(*shaders))) + struct.pack("<4H", n, n, 0, 0) + Q(0, 0, put(Q(table)), 0))
        model = bytearray(Q(0, put(Q(*geoms))) + struct.pack("<4H", n, n, 0, n) + Q(put(box(lo, hi) + b"".join(box(*b) for b in boxes)), put(struct.pack(f"<{n}H", *range(n))), 0, 0, 0))
        ranges = b"".join(struct.pack("<2H", i, i + 1) for i in range(n))
        more = put(b"".join(Q(put(d)) + struct.pack("<4H", c, c, 0, 0) for d, c in (
            (struct.pack(f"<{4 * n}f", *range(100 * k, 100 * k + 4 * n)), 4 * n), (struct.pack("<2H", 0, 1), 1), (struct.pack("<2H", 0, n), 1), (ranges, n), (blocks, n))))
        root = bytearray(0xE0)
        struct.pack_into("<Q", root, 16, group)
        struct.pack_into("<3ff3f", root, 32, *(lo + hi) / 2, 9, *lo)
        struct.pack_into("<3f", root, 64, *hi)
        struct.pack_into("<Q", root, 80, put(Q(put(model))))
        struct.pack_into("<Q", root, 0xB0, more)
        struct.pack_into("<Q", root, 0xD0, S0)
        found[joaat(f"{tile}_{k}")] = put(root)
    n = len(found)
    struct.pack_into("<Q", S, 8, S0 + 0x40)
    names, ways = put(struct.pack(f"<{n}I", *sorted(found))), put(Q(*(found[h] for h in sorted(found))))
    struct.pack_into("<Q2H", S, 0x20, names, n, n)
    struct.pack_into("<Q2H", S, 0x30, ways, n, n)
    return J.packed(S, G)


class Joins(unittest.TestCase):
    def setUp(self):
        NAMES.clear()
        old = J.DW, J.ZDR, J.PARTS
        self.addCleanup(lambda: (setattr(J, "DW", old[0]), setattr(J, "ZDR", old[1]), setattr(J, "PARTS", old[2])))
        J.DW, J.ZDR = NS(fnv64=lambda b: 0x1234567890), NS(Resource=Resource, Drawable=Drawable)

    def test_one_object_with_every_part_where_it_was(self):
        raw = made("lsd_1_2", [(5, [(0, 0, 0), None, (10, 5, 2)]), (5, [(3, 4, 5), None]), (5, [(-20, 0, 1)])])
        places = {0: (100., 200., 10.), 1: (107., 190., 14.), 2: (100., 200., 30.)}
        new, rows = J.join(raw, "lsd_1_2", places, joaat)
        self.assertEqual([r[0] for r in rows], ["lsd_1_2_0"])
        self.assertEqual(len(rows[0][4]), 4)                                # the two empty parts are gone
        self.assertLess(J.compare(raw, new, "lsd_1_2", places, {"lsd_1_2_0": rows[0][1]}, joaat), 1e-5)
        r = J.resource_of(new)
        self.assertEqual(list(J.roots(r)), [joaat("lsd_1_2_0")])
        at = J.roots(r)[joaat("lsd_1_2_0")]
        d, m = J.drawable(r, at)
        self.assertEqual((d.shader_count, r.sys[at + 0x80], r.sp(at + 0xD0)), (4, 1, None))
        self.assertTrue(np.allclose(np.add(d.bmin, rows[0][1]), (80, 194, 10)))
        self.assertTrue(np.allclose(np.add(d.bmax, rows[0][1]), (111, 207, 34)))
        more = r.sp(at + 0xB0)
        self.assertEqual(struct.unpack_from("<8H", r.sys, r.sp(more + 48)), (0, 1, 1, 2, 2, 3, 3, 4))
        self.assertEqual(struct.unpack_from("<2H", r.sys, r.sp(more + 32)), (0, 4))
        first = np.array(struct.unpack_from("<3f", r.sys, r.sp(more + 64))) + rows[0][1]
        self.assertTrue(np.allclose(first, (100 + 1 / 3, 200 + 2 / 3, 11), atol=1e-4))

    def test_a_moved_point_or_a_changed_part_is_noticed(self):
        raw = made("lsd_1_2", [(5, [(0, 0, 0)]), (5, [(3, 4, 5)])])
        places = {0: (0., 0., 0.), 1: (6., 0., 0.)}
        new, rows = J.join(raw, "lsd_1_2", places, joaat)
        wrong = {"lsd_1_2_0": np.add(rows[0][1], (1, 0, 0))}
        self.assertGreater(J.compare(raw, new, "lsd_1_2", places, wrong, joaat), .9)
        r = J.resource_of(new)
        g = J.drawable(r, J.roots(r)[joaat("lsd_1_2_0")])[1].geometries[0]
        bad = bytearray(new)
        bad[16 + len(r.sys) + g.vb.data + 130] ^= 1
        with self.assertRaises(ValueError):
            J.compare(raw, bytes(bad), "lsd_1_2", places, {"lsd_1_2_0": rows[0][1]}, joaat)

    def test_other_tints_stay_apart(self):
        raw = made("lsd_1_2", [(5, [(0, 0, 0)]), (6, [(3, 4, 5)]), (5, [(1, 1, 1)])])
        places = dict.fromkeys(range(3), (0., 0., 0.))
        new, rows = J.join(raw, "lsd_1_2", places, joaat)
        self.assertEqual([sorted(p.piece for p in x[4]) for x in rows], [[0, 2], [1]])
        J.compare(raw, new, "lsd_1_2", places, {x[0]: x[1] for x in rows}, joaat)
        self.assertIsNone(J.join(made("lsd_1_2", [(5, [(0, 0, 0)]), (6, [(0, 0, 0)])]), "lsd_1_2", {0: (0., 0., 0.), 1: (0., 0., 0.)}, joaat))

    def test_too_many_parts_make_two(self):
        J.PARTS = 3
        raw = made("lsd_1_2", [(5, [(30 * i, 0, 0), (30 * i, 9, 0)]) for i in range(3)])
        places = dict.fromkeys(range(3), (0., 0., 0.))
        new, rows = J.join(raw, "lsd_1_2", places, joaat)
        self.assertEqual([len(x[4]) for x in rows], [3, 3])
        J.compare(raw, new, "lsd_1_2", places, {x[0]: x[1] for x in rows}, joaat)

    def test_a_tower_is_cut_where_one_origin_does_not_reach(self):
        part = lambda a, b: NS(lo=np.array([0., 0, a]), hi=np.array([10., 10, b]))
        tower = [part(z, z + 100) for z in (0, 50, 600, 300, 700)]
        for s in J.shares(tower):
            lo, hi, at = J.middle(s)
            self.assertLessEqual(max((at - lo).max(), (hi - at).max()), J.REACH)
        self.assertEqual(sorted(len(s) for s in J.shares(tower)), [1, 2, 2])
        with self.assertRaises(ValueError):
            J.shares([part(0, 400)])

    def test_pieces_that_do_not_fit_the_list_stop_it(self):
        raw = made("lsd_1_2", [(5, [(0, 0, 0)]), (5, [(3, 4, 5)])])
        with self.assertRaises(ValueError):
            J.join(raw, "lsd_1_2", {0: (0., 0., 0.)}, joaat)
        with self.assertRaises(ValueError):
            J.join(raw, "lsd_1_2", {0: (0., 0., 0.), 1: (.5, 0., 0.)}, joaat)


class Lists(unittest.TestCase):
    def test_record_follows_the_parts(self):
        rows = [("lsd_1_2_0", [1., 2., 3.], None, None, [(0, 2, 5, 0), (1, 0, 1, 0), (1, 3, 4, 0)])]
        old = [((9, 9, 9), ["b0", "b1"]), ((8, 8, 8), ["a0", "a1"])]        # the file has piece 1 first
        slots = {(1, 1): 0, (1, 3): 1, (0, 0): 0, (0, 2): 1}
        self.assertEqual(J.record(old, [1, 0], rows)(slots), [((1., 2., 3.), ["a1", "b1"])])

    def test_types_lose_the_gone_and_keep_the_rest(self):
        size, n = 184, 4
        at = dict(bbMin=64, bbMax=76, bsCentre=88, bsRadius=100)

        class Meta:
            def __init__(self, data):
                self.s = bytearray(data)
                self.blocks = [(1, *struct.unpack_from("<II", self.s, 0x104)), (2, *struct.unpack_from("<II", self.s, 0x114))]
                self.structs = {1: (size, {})}

            def u64(self, o):
                return struct.unpack_from("<Q", self.s, o)[0]

            def field(self, _, f):
                return at[f]

            def where(self, p, size=1):
                return self.blocks[(p & 0xFFFFF) - 1][2] + (p >> 20)

        def found(m):
            k = struct.unpack_from("<H", m.s, 0x88)[0]
            row = m.where(m.u64(0x80))
            return 0x80, [m.u64(row + 8 * i) for i in range(k)]
        s = bytearray(0x200) + b"".join(bytes(8) + struct.pack("<Q", 10 + i) + bytes(size - 16) for i in range(n)) + struct.pack(f"<{n}Q", *(1 | i * size << 20 for i in range(n)))
        struct.pack_into("<Q", s, 0x38, J.S0 + 0x100)
        struct.pack_into("<3I", s, 0x100, 1, n * size, 0x200)
        struct.pack_into("<3I", s, 0x110, 2, n * 8, 0x200 + n * size)
        struct.pack_into("<Q2H", s, 0x80, 2, n, n)
        mt = NS(Meta=Meta, _archetypes=found, BLOCK_MASK=0xFFFFF, BASE=J.S0)
        raw, had, have = J.types(bytes(16) + bytes(s), mt, int, {"10": ((-3, -4, 0), (3, 4, 0))}, {"11", "13"})
        m = Meta(raw[16:])
        _, ways = found(m)
        self.assertEqual((had, have, [m.u64(m.where(w) + 8) for w in ways]), (4, 2, [10, 12]))
        self.assertEqual(struct.unpack_from("<10f", m.s, m.where(ways[0]) + 64), (-3, -4, 0, 3, 4, 0, 0, 0, 0, 5))
        self.assertEqual([b[1] for b in m.blocks], [2 * size, 16])
        with self.assertRaises(ValueError):
            J.types(bytes(16) + bytes(s), mt, int, {}, {"99"})


if __name__ == "__main__":
    unittest.main()

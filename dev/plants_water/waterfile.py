"""Combines the base title's stock water list with the island's inland water quads -> out/water/B_sea_cut/water.zmt.

Cuts the base sea quads under the island where inland water sits above sea level so no two
water heights overlap, without modifying any base title archive.
Uses OB_WORK_DIR environment variable.
"""
import json
import os
import struct

import numpy as np

WORK = os.environ["OB_WORK_DIR"]
os.chdir(WORK)

B = open("src6/WATER.#mt", "rb").read()
N = 2629
F = 0x30
E = F + 44 * N
ROOT = 0x1C410
assert (E + 15) // 16 * 16 == ROOT and B[8:12] == bytes.fromhex("a600c773")
assert struct.unpack_from("<I", B, 12)[0] == 44 * N and struct.unpack_from("<HH", B, ROOT + 0xE8) == (N, N)
tail = B[ROOT + 0x100 :]
assert tail[:4] == b"LSCH" and struct.unpack_from(">I", B, 4)[0] == ROOT + 0x100

own = [B[F + 44 * i : F + 44 * i + 44] for i in range(N)]
like = own[0]


def piece(x0, y0, x1, y1, z, s=0, a=26):
    return struct.pack("<4h4B", x0, y0, x1, y1, a, a, a, a) + like[12:24] + struct.pack("<fB", z, s) + like[29:]


def jo(d, h=0x3FAC7125):
    for x in d:
        h = (h + (x - 256 if x > 127 else x)) & 0xFFFFFFFF
        h = (h + (h << 10)) & 0xFFFFFFFF
        h ^= h >> 6
    h = (h + (h << 3)) & 0xFFFFFFFF
    h ^= h >> 11
    return (h + (h << 15)) & 0xFFFFFFFF


def build(P):
    n = len(P)
    d = b"".join(P)
    assert n < 65536
    e = F + len(d)
    r = (e + 15) // 16 * 16
    root = bytearray(B[ROOT : ROOT + 0x100])
    struct.pack_into("<HH", root, 0xE8, n, n)
    o = bytearray(B[:F] + d + bytes(r - e) + root + tail)
    struct.pack_into("<I", o, 12, len(d))
    struct.pack_into(">I", o, 4, r + 0x100)
    c = o.rfind(b"CHKS")
    struct.pack_into(">I", o, c + 8, len(o))
    o[c + 12 : c + 16] = bytes(4)
    q = bytearray(o)
    q[c + 8 : c + 16] = bytes(8)
    struct.pack_into(">I", o, c + 12, jo(q))
    return bytes(o)


assert build(own) == B
Q = json.load(open("v_quads.json"))
ours = [piece(*q[:4], q[4], q[5]) for q in Q]
assert all(v % 2 == 0 for q in Q for v in q[:4])


def put(name, P):
    os.makedirs(f"out/water/{name}", exist_ok=True)
    b = build(P)
    open(f"out/water/{name}/water.zmt", "wb").write(b)
    print(name, "pieces", len(P), "bytes", len(b))


put("A_added", own + ours)

L = np.load(os.environ.get("OB_LAND_ALL", os.path.join(WORK, "rest", "land_all.npz")))
A = L["z"]
X0, Y0 = int(L["x0"]), int(L["y0"])
S = [
    (i, struct.unpack_from("<4h", p))
    for i, p in enumerate(own)
    if struct.unpack_from("<4h", p)[0] == -19456 and struct.unpack_from("<4h", p)[1] in (5436, 5834)
]
keep = [p for i, p in enumerate(own) if i not in dict(S)]
new = []
cut = 0

for i, (x0, y0, x1, y1) in S:
    z, s = struct.unpack_from("<fB", own[i], 24)
    hole = set()
    for q in Q:
        for a in range((q[0] - x0) // 64, (q[2] - 1 - x0) // 64 + 1):
            for b in range((q[1] - y0) // 64, (q[3] - 1 - y0) // 64 + 1):
                if a * 64 + x0 + 64 <= x1 and b * 64 + y0 + 64 <= y1 and a >= 0 and b >= 0:
                    hole.add((a, b))
    good = set()
    for a, b in hole:
        q = A[b * 64 + y0 - Y0 : b * 64 + y0 + 64 - Y0, a * 64 + x0 - X0 : a * 64 + x0 + 64 - X0]
        if q.size and (q > 0.6).mean() > 0.999:
            good.add((a, b))
    cut += len(good)
    H = (y1 - y0) // 64

    def strip(b0, b1, holes):
        ys = b0 * 64 + y0
        ye = y1 if b1 >= H else b1 * 64 + y0
        x = x0
        if ye <= ys:
            return
        for a in sorted(holes) + [None]:
            e = x1 if a is None else a * 64 + x0
            if e > x:
                new.append(piece(x, ys, e, ye, z, s))
            if a is not None:
                x = a * 64 + x0 + 64

    b = 0
    while b < H or (b == H and b * 64 + y0 < y1):
        h = frozenset(a for a, c in good if c == b)
        e = b + 1
        while e < H and frozenset(a for a, c in good if c == e) == h:
            e += 1
        strip(b, e if e < H else H + 1, h)
        b = e if e < H else H + 1

put("B_sea_cut", keep + new + ours)

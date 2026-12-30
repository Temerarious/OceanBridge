"""Engine-level 16 m per-pixel ocean wave-height clamp for add-on islands.

Modifies only the `ocean_wave_control` (1024x2112 BC1) map inside the base
title's `ocean_control_maps` texture dictionary so inland lakes, rivers,
canals, harbors, pools, and sheltered coastlines around add-on islands stay
calm and never undulate over land, while keeping every stock block outside
add-on island footprints bit-for-bit identical.

Outputs a drop-in `ocean_control_maps.ztd` override (0 add-on slots).

Usage:
    ocean_wave_clamp.py <stock_ocean_control_maps.#td> <out_ocean_control_maps.ztd> <land1.npz> [land2.npz ...]
"""
from __future__ import annotations

import collections
import functools
import math
import os
import struct
import sys
import time
import numpy as np


# Stock grid bounds from base title GridAtlasInfo (waterfogatlas_gridinfo.meta):
# origin=(-5120, 7680), width=16384, height=33792 -> 1024x2112 at 16 m/pixel.
GRID_W = 1024
GRID_H = 2112
CELL_M = 16.0
GRID_X0 = -13312.0
GRID_YTOP = 24576.0

# Texture-dictionary tile swizzle patterns (4 KB tiles, 8-byte BC1 blocks)
_PATTERNS = [
    [1, 2, 3, 4, -1, -2, -3, -4, -5, 5, -6, 6],
    [0, 1, 2, 3, -1, -2, -3, 4, -4, 5, -5, 6],
    [0, 0, 1, 2, -1, -2, -3, 3, -4, 4, -5, 5],
    [0, 0, 0, 1, -1, -2, 2, 3, -3, 4, -4, 5],
    [0, 0, 0, 0, -1, -2, 1, 2, -3, 3, -4, 4],
]
_TILE = 4096
_FORMATS = {
    54: (2, 1), 56: (2, 1), 28: (4, 1), 87: (4, 1), 61: (1, 1),
    71: (8, 4), 80: (8, 4), 77: (16, 4), 83: (16, 4), 95: (16, 4), 98: (16, 4),
}

# Calibrated wave-strength RGB curves (0..1): (R=wave strength, G=kind, B=period/calm)
LAKE_RGB = np.array([0.00, 0.35, 0.63], dtype=np.float32)
SHORE_RGB = np.array([0.02, 0.38, 0.63], dtype=np.float32)
SHELF_RGB = np.array([0.14, 0.54, 0.65], dtype=np.float32)


def _spread(pattern: list[int], v: int, along: bool) -> int:
    r = 0
    for bit, s in enumerate(pattern):
        if (s > 0) if along else (s < 0):
            r |= ((v >> (abs(s) - 1)) & 1) << bit
    return r


@functools.lru_cache(16)
def _places(piece: int, across: int, down: int, ta: int, td: int, tiles: int) -> list[int]:
    pat = _PATTERNS[piece.bit_length() - 1]
    xs = [(x // ta) * _TILE | _spread(pat, x, True) for x in range(across)]
    out: list[int] = []
    for y in range(down):
        row = (y // td) * tiles * _TILE + _spread(pat, y, False)
        out.extend(row + x for x in xs)
    return out


class TexturePicture:
    def __init__(self, name: str, w: int, h: int, fmt: int, at: int):
        self.name, self.w, self.h, self.fmt, self.at = name, w, h, fmt, at
        self.piece, side = _FORMATS[fmt]
        self.across = (w + side - 1) // side
        self.down = (h + side - 1) // side
        lg = self.piece.bit_length() - 1
        self.ta = 1 << (6 - lg // 2)
        self.td = 1 << (6 - (lg + 1) // 2)
        self.tiles = (self.across + self.ta - 1) // self.ta
        self.size = self.tiles * ((self.down + self.td - 1) // self.td) * _TILE

    def places(self) -> list[int]:
        return _places(self.piece, self.across, self.down, self.ta, self.td, self.tiles)


class TextureDict:
    """Reads an unpacked .#td (or RSC8 .ztd), edits one picture, and writes RSC8 .ztd."""

    def __init__(self, path: str):
        raw = open(path, "rb").read()
        if raw[:4] in (b"RSC8", b"8CSR"):
            sys_sz = struct.unpack_from("<I", raw, 8)[0] & 0x7FFFFFF0
            self.system = raw[16 : 16 + sys_sz]
            self.graphics = bytearray(raw[16 + sys_sz :])
            b = self.system
            has_rsc = True
        else:
            b = raw
            has_rsc = False
        u = struct.unpack_from
        n = u("<H", b, 0x28)[0]
        first = u("<Q", b, 0x30)[0] & 0xFFFFFFF
        self.pictures: list[TexturePicture] = []
        for i in range(n):
            o = u("<Q", b, first + 8 * i)[0] & 0xFFFFFFF
            nm = u("<Q", b, o + 0x30)[0] & 0xFFFFFFF
            nm = nm if b[nm : nm + 1].isalnum() else nm + 8
            w, h = u("<2H", b, o + 0x38)
            name = b[nm : b.index(b"\0", nm)].decode("latin1")
            fmt = b[o + 0x3F]
            at = u("<Q", b, o + 0x18)[0] & 0xFFFFFFF
            self.pictures.append(TexturePicture(name, w, h, fmt, at))
        if not has_rsc:
            end = max(p.at + p.size for p in self.pictures)
            cut = len(b) - end
            if cut > 0x1000:
                cut = len(b) - ((end + 0xFFFF) & ~0xFFFF)
            self.system = b[:cut]
            self.graphics = bytearray(b[cut:])

    def picture(self, name: str) -> TexturePicture:
        for p in self.pictures:
            if p.name == name:
                return p
        raise KeyError(f"Picture {name!r} not found in texture dictionary")

    def read_linear(self, p: TexturePicture) -> bytearray:
        g, n = self.graphics, p.piece
        out = bytearray(p.across * p.down * n)
        for i, a in enumerate(p.places()):
            out[i * n : i * n + n] = g[p.at + a : p.at + a + n]
        return out

    def write_linear(self, p: TexturePicture, linear: bytes | bytearray) -> None:
        g, n = self.graphics, p.piece
        g[p.at : p.at + p.size] = bytes(p.size)
        for i, a in enumerate(p.places()):
            g[p.at + a : p.at + a + n] = linear[i * n : i * n + n]

    def to_ztd(self) -> bytes:
        def pad(s: bytes | bytearray) -> bytes:
            align = 0x10000 if len(s) > 0x10000 else 16
            rem = (-len(s)) % align
            return bytes(s) + (b"\x00" * rem)

        sys_p = pad(self.system)
        gfx_p = pad(self.graphics)
        hdr = struct.pack("<4I", 0x38435352, 0x1F03, len(sys_p), 3 | len(gfx_p))
        return hdr + sys_p + gfx_p


def decode_bc1_block(blk: bytes | memoryview) -> np.ndarray:
    """Decode one 8-byte BC1 block into (4, 4, 3) float32 in [0, 1]."""
    c0, c1, bits = struct.unpack_from("<HHI", blk, 0)
    rgb0 = np.array([(c0 >> 11) / 31.0, ((c0 >> 5) & 63) / 63.0, (c0 & 31) / 31.0], dtype=np.float32)
    rgb1 = np.array([(c1 >> 11) / 31.0, ((c1 >> 5) & 63) / 63.0, (c1 & 31) / 31.0], dtype=np.float32)
    if c0 > c1:
        pal = np.stack([rgb0, rgb1, (2.0 * rgb0 + rgb1) / 3.0, (rgb0 + 2.0 * rgb1) / 3.0], axis=0)
    else:
        pal = np.stack([rgb0, rgb1, 0.5 * (rgb0 + rgb1), np.zeros(3, dtype=np.float32)], axis=0)
    idx = np.array([(bits >> (2 * i)) & 3 for i in range(16)], dtype=np.int32)
    return pal[idx].reshape(4, 4, 3)


def encode_bc1_block(px: np.ndarray) -> bytes:
    """Encode a (4, 4, 3) float32 block in [0, 1] into an 8-byte BC1 block."""
    flat = np.clip(px.reshape(16, 3), 0.0, 1.0)
    # Pick min/max endpoints along principal axis (lexicographic min/max matches reference bc1)
    lo_i = 0
    hi_i = 0
    for i in range(1, 16):
        if tuple(flat[i]) < tuple(flat[lo_i]):
            lo_i = i
        if tuple(flat[i]) > tuple(flat[hi_i]):
            hi_i = i
    a = flat[lo_i]
    b = flat[hi_i]

    def c565(c: np.ndarray) -> int:
        return (int(round(float(c[0]) * 31.0)) << 11) | (int(round(float(c[1]) * 63.0)) << 5) | int(round(float(c[2]) * 31.0))

    va = c565(a)
    vb = c565(b)
    bits = 0
    if va != vb:
        if vb < va:
            va, vb = vb, va
            a, b = b, a
        d = b - a
        denom = float(np.dot(d, d))
        lut = (1, 3, 2, 0)
        for i in range(16):
            t = float(np.dot(flat[i] - a, d)) / denom if denom > 1e-12 else 0.0
            q = min(3, max(0, int(round(t * 3.0))))
            bits |= lut[q] << (2 * i)
        return struct.pack("<HHI", vb, va, bits)
    return struct.pack("<HHI", va, vb, 0)


def smoothstep(a: float, b: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - a) / max(1e-9, b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def rasterize_island_mask(npz_path: str) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Sample a 1 m heightfield (.npz with z, x0, y0) onto the 16 m ocean_wave_control grid.

    Returns (land_mask_16m, (py0, py1, px0, px1)) where land_mask is True for z > 0.3 m.
    """
    q = np.load(npz_path)
    z = q["z"]
    x0 = float(q["x0"])
    y0 = float(q["y0"])
    rows, cols = z.shape
    wx_min, wx_max = x0, x0 + cols - 1
    wy_min, wy_max = y0, y0 + rows - 1

    # Pad bounding box by 640 m (40 pixels) for offshore wave transition
    pad_px = 42
    px0 = max(0, int(math.floor((wx_min - GRID_X0) / CELL_M)) - pad_px)
    px1 = min(GRID_W, int(math.ceil((wx_max - GRID_X0) / CELL_M)) + pad_px)
    py0 = max(0, int(math.floor((GRID_YTOP - wy_max) / CELL_M)) - pad_px)
    py1 = min(GRID_H, int(math.ceil((GRID_YTOP - wy_min) / CELL_M)) + pad_px)

    sub_h = py1 - py0
    sub_w = px1 - px0
    land = np.zeros((sub_h, sub_w), dtype=bool)
    if sub_h <= 0 or sub_w <= 0:
        return land, (py0, py1, px0, px1)

    # Sample 4x4 sub-points inside each 16 m cell so narrow piers/canals/banks are captured accurately
    xs = GRID_X0 + (np.arange(px0, px1, dtype=np.float64) + 0.5) * CELL_M
    ys = GRID_YTOP - (np.arange(py0, py1, dtype=np.float64) + 0.5) * CELL_M
    for dy in (-4.0, 4.0):
        ry = np.rint(ys + dy - y0).astype(np.int64)
        valid_y = (ry >= 0) & (ry < rows)
        for dx in (-4.0, 4.0):
            cx = np.rint(xs + dx - x0).astype(np.int64)
            valid_x = (cx >= 0) & (cx < cols)
            if not np.any(valid_y) or not np.any(valid_x):
                continue
            iy = np.where(valid_y)[0]
            ix = np.where(valid_x)[0]
            patch = z[np.ix_(ry[iy], cx[ix])]
            land[np.ix_(iy, ix)] |= (patch > 0.3)
    return land, (py0, py1, px0, px1)


def compute_inland_and_distance(land: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute (inland_water_mask, sheltered_mask, dist_m) on a 16 m boolean land subgrid."""
    h, w = land.shape
    # 1. Flood-fill open ocean from the 4 borders of the padded subgrid
    ocean = np.zeros((h, w), dtype=bool)
    q: collections.deque[tuple[int, int]] = collections.deque()
    for x in range(w):
        if not land[0, x]:
            ocean[0, x] = True
            q.append((0, x))
        if not land[h - 1, x]:
            ocean[h - 1, x] = True
            q.append((h - 1, x))
    for y in range(h):
        if not land[y, 0] and not ocean[y, 0]:
            ocean[y, 0] = True
            q.append((y, 0))
        if not land[y, w - 1] and not ocean[y, w - 1]:
            ocean[y, w - 1] = True
            q.append((y, w - 1))
    while q:
        y, x = q.popleft()
        if y > 0 and not land[y - 1, x] and not ocean[y - 1, x]:
            ocean[y - 1, x] = True
            q.append((y - 1, x))
        if y + 1 < h and not land[y + 1, x] and not ocean[y + 1, x]:
            ocean[y + 1, x] = True
            q.append((y + 1, x))
        if x > 0 and not land[y, x - 1] and not ocean[y, x - 1]:
            ocean[y, x - 1] = True
            q.append((y, x - 1))
        if x + 1 < w and not land[y, x + 1] and not ocean[y, x + 1]:
            ocean[y, x + 1] = True
            q.append((y, x + 1))

    inland = (~land) & (~ocean)

    # 2. Multi-source Euclidean-approximated distance (in meters) from land
    #    Using two-pass chamfer (1.0 orthogonal, 1.4142 diagonal) * 16.0 m
    INF = 1e6
    dist = np.where(land, 0.0, INF).astype(np.float32)
    for y in range(h):
        if y > 0:
            dist[y] = np.minimum(dist[y], dist[y - 1] + 1.0)
            dist[y, 1:] = np.minimum(dist[y, 1:], dist[y - 1, :-1] + 1.4142135)
            dist[y, :-1] = np.minimum(dist[y, :-1], dist[y - 1, 1:] + 1.4142135)
        for x in range(1, w):
            if dist[y, x - 1] + 1.0 < dist[y, x]:
                dist[y, x] = dist[y, x - 1] + 1.0
        for x in range(w - 2, -1, -1):
            if dist[y, x + 1] + 1.0 < dist[y, x]:
                dist[y, x] = dist[y, x + 1] + 1.0
    for y in range(h - 1, -1, -1):
        if y + 1 < h:
            dist[y] = np.minimum(dist[y], dist[y + 1] + 1.0)
            dist[y, 1:] = np.minimum(dist[y, 1:], dist[y + 1, :-1] + 1.4142135)
            dist[y, :-1] = np.minimum(dist[y, :-1], dist[y + 1, 1:] + 1.4142135)
        for x in range(1, w):
            if dist[y, x - 1] + 1.0 < dist[y, x]:
                dist[y, x] = dist[y, x - 1] + 1.0
        for x in range(w - 2, -1, -1):
            if dist[y, x + 1] + 1.0 < dist[y, x]:
                dist[y, x] = dist[y, x + 1] + 1.0
    dist_m = dist * CELL_M

    # 3. Sheltered coves / harbors / canals / river mouths:
    #    Cast 16 compass rays up to 1200 m (75 cells) from water pixels within 320 m of land;
    #    if >= 10 of 16 rays hit land, clamp as calm sheltered water (LAKE).
    near_water = (~land) & (~inland) & (dist_m <= 320.0)
    sheltered = np.zeros((h, w), dtype=bool)
    wy_idx, wx_idx = np.where(near_water)
    if len(wy_idx) > 0:
        hits = np.zeros(len(wy_idx), dtype=np.int32)
        for k in range(16):
            ang = k * math.pi / 8.0
            dx = math.cos(ang)
            dy = math.sin(ang)
            ray_hit = np.zeros(len(wy_idx), dtype=bool)
            for step in range(2, 76, 3):
                ry = np.rint(wy_idx + dy * step).astype(np.int32)
                rx = np.rint(wx_idx + dx * step).astype(np.int32)
                inside = (ry >= 0) & (ry < h) & (rx >= 0) & (rx < w)
                active = inside & (~ray_hit)
                if not np.any(active):
                    continue
                idx_a = np.where(active)[0]
                ray_hit[idx_a] |= land[ry[idx_a], rx[idx_a]]
            hits += ray_hit.astype(np.int32)
        sheltered[wy_idx[hits >= 10], wx_idx[hits >= 10]] = True

    return inland, sheltered, dist_m


def clamp_ocean_control_maps(stock_td_path: str, out_ztd_path: str, land_npz_paths: list[str]) -> dict:
    t0 = time.time()
    td = TextureDict(stock_td_path)
    pic = td.picture("ocean_wave_control")
    if (pic.w, pic.h) != (GRID_W, GRID_H) or pic.piece != 8:
        raise ValueError(f"Unexpected ocean_wave_control shape/format: {pic.w}x{pic.h} piece={pic.piece}")

    linear = td.read_linear(pic)
    bx_cnt, by_cnt = pic.across, pic.down  # 256 x 528

    # Track which 4x4 blocks are modified so all untouched base-title blocks stay bit-for-bit identical
    dirty_blocks: set[tuple[int, int]] = set()
    img_cache: dict[tuple[int, int], np.ndarray] = {}

    def get_block_pixels(by: int, bx: int) -> np.ndarray:
        key = (by, bx)
        arr = img_cache.get(key)
        if arr is None:
            off = (by * bx_cnt + bx) * 8
            arr = decode_bc1_block(memoryview(linear)[off : off + 8])
            img_cache[key] = arr
        return arr

    stats = {"islands": len(land_npz_paths), "pixels_clamped": 0, "inland_px": 0, "sheltered_px": 0, "blocks_encoded": 0}

    for npz_path in land_npz_paths:
        land, (py0, py1, px0, px1) = rasterize_island_mask(npz_path)
        inland, sheltered, dist_m = compute_inland_and_distance(land)
        stats["inland_px"] += int(inland.sum())
        stats["sheltered_px"] += int(sheltered.sum())

        # Pixels affected: land, inland lakes/rivers, sheltered coves, or within 640 m of shore
        affected = land | inland | sheltered | (dist_m <= 640.0)
        ay, ax = np.where(affected)
        for ly, lx in zip(ay.tolist(), ax.tolist()):
            gy = py0 + ly
            gx = px0 + lx
            by, ry = divmod(gy, 4)
            bx, rx = divmod(gx, 4)
            blk = get_block_pixels(by, bx)
            orig = blk[ry, rx]

            if land[ly, lx] or inland[ly, lx] or sheltered[ly, lx]:
                target = LAKE_RGB
            else:
                d = float(dist_m[ly, lx])
                if d <= 160.0:
                    t = d / 160.0
                    t = t * t * (3.0 - 2.0 * t)
                    target = SHORE_RGB * (1.0 - t) + SHELF_RGB * t
                else:
                    t = (d - 160.0) / 480.0
                    t = t * t * (3.0 - 2.0 * t)
                    target = SHELF_RGB * (1.0 - t) + orig * t

            # Only reduce wave strength (never make already-calmer stock pixels rougher!)
            if float(target[0]) < float(orig[0]) - 0.005:
                blk[ry, rx] = target
                dirty_blocks.add((by, bx))
                stats["pixels_clamped"] += 1

    for by, bx in dirty_blocks:
        off = (by * bx_cnt + bx) * 8
        linear[off : off + 8] = encode_bc1_block(img_cache[(by, bx)])
    stats["blocks_encoded"] = len(dirty_blocks)

    td.write_linear(pic, linear)
    out_bytes = td.to_ztd()
    os.makedirs(os.path.dirname(os.path.abspath(out_ztd_path)), exist_ok=True)
    tmp = out_ztd_path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(out_bytes)
    os.replace(tmp, out_ztd_path)
    stats["elapsed_s"] = round(time.time() - t0, 2)
    stats["out_bytes"] = len(out_bytes)
    return stats


def main() -> None:
    if len(sys.argv) < 4:
        print("Usage: ocean_wave_clamp.py <stock_ocean_control_maps.#td> <out.ztd> <land1.npz> [land2.npz ...]")
        sys.exit(2)
    stats = clamp_ocean_control_maps(sys.argv[1], sys.argv[2], sys.argv[3:])
    print(f"ocean_wave_clamp: {stats}", flush=True)


if __name__ == "__main__":
    main()

"""Pack a road network graph (nodes + bidirectional links) into native 512 m CPathRegion
buckets (60x80 grid: X in [-15360..15360], Y in [-20480..20480]) for runtime injection into
CPathFind, enabling native in-game GPS routing, street queries, and road-snapped navigation
across the add-on island and connecting bridge.

Binary format (OBPR v1):
  Header: magic='OBPR' (4B), version=1 (u32), region_count (u32)
  Per region:
    region_idx (u16), node_count (u16), link_count (u32)
    nodes[node_count]:  x(f32), y(f32), z(f32), street_hash(u32), first_link(u16), link_count(u8), node_type(u8)  [20 B]
    links[link_count]:  dst_region(u16), dst_node(u16), length(f32), lanes_fwd(u8), lanes_bwd(u8), pad(u16)      [12 B]
"""
from __future__ import annotations

import struct
import numpy as np

GRID_COLS = 60
GRID_ROWS = 80
CELL_SIZE = 512.0
BIAS_X = 30.0
BIAS_Y = 40.0


def world_to_region_idx(x: float, y: float) -> int:
    col = int(np.floor(x / CELL_SIZE + BIAS_X))
    row = int(np.floor(y / CELL_SIZE + BIAS_Y))
    if 0 <= col < GRID_COLS and 0 <= row < GRID_ROWS:
        return row * GRID_COLS + col
    return -1


def pack_road_graph_to_regions(
    positions: np.ndarray,
    links: list[tuple[int, int, int, int]],
    street_hashes: np.ndarray | None = None,
) -> tuple[bytes, dict]:
    """Pack world-space road positions (N, 3) and undirected links (a, b, lanes_f, lanes_b)
    into OBPR v1 binary bytes with each region's nodes sorted by Y ascending (required by
    CPathFind's binary-search NarrowYRange).
    """
    n = len(positions)
    if street_hashes is None:
        street_hashes = np.zeros(n, dtype=np.uint32)

    # Group nodes into 512m CPathRegion buckets
    reg_nodes_raw: dict[int, list[int]] = {}
    for i in range(n):
        ridx = world_to_region_idx(float(positions[i, 0]), float(positions[i, 1]))
        if ridx >= 0:
            reg_nodes_raw.setdefault(ridx, []).append(i)

    # Sort each region's nodes by Y ascending and build global_idx -> (region_idx, local_idx)
    node_loc: dict[int, tuple[int, int]] = {}
    reg_sorted: dict[int, list[int]] = {}
    for ridx, gids in sorted(reg_nodes_raw.items()):
        gids.sort(key=lambda idx: (float(positions[idx, 1]), float(positions[idx, 0])))
        if len(gids) > 65534:
            gids = gids[:65534]
        reg_sorted[ridx] = gids
        for li, gid in enumerate(gids):
            node_loc[gid] = (ridx, li)

    # Build outgoing directed link lists per global node
    outgoing: dict[int, list[tuple[int, int, float, int, int]]] = {}
    for a, b, lf, lb in links:
        if a not in node_loc or b not in node_loc or a == b:
            continue
        dist = float(np.linalg.norm(positions[a] - positions[b]))
        if dist < 0.5 or dist > 260.0:
            continue
        ra, la = node_loc[a]
        rb, lb_idx = node_loc[b]
        lf_c = max(1, min(7, int(lf) if lf > 0 else 1))
        lb_c = max(1, min(7, int(lb) if lb > 0 else 1))
        outgoing.setdefault(a, []).append((rb, lb_idx, dist, lf_c, lb_c))
        outgoing.setdefault(b, []).append((ra, la, dist, lb_c, lf_c))

    buf = bytearray()
    buf += struct.pack("<4sII", b"OBPR", 1, len(reg_sorted))
    total_nodes = 0
    total_links = 0

    for ridx, gids in reg_sorted.items():
        r_links: list[tuple[int, int, float, int, int]] = []
        r_nodes_packed = bytearray()
        for gid in gids:
            outs = outgoing.get(gid, [])[:15]
            first_link = len(r_links)
            if first_link + len(outs) > 65535:
                outs = []
            for entry in outs:
                r_links.append(entry)
            x, y, z = float(positions[gid, 0]), float(positions[gid, 1]), float(positions[gid, 2])
            sh = int(street_hashes[gid]) & 0xFFFFFFFF
            ntype = 5 if any(e[3] >= 3 for e in outs) else 10
            r_nodes_packed += struct.pack("<fffIHBB", x, y, z, sh, first_link, len(outs), ntype)

        r_links_packed = bytearray()
        for dst_r, dst_n, dist, lf_c, lb_c in r_links:
            r_links_packed += struct.pack("<HHfBBH", dst_r, dst_n, dist, lf_c, lb_c, 0)

        buf += struct.pack("<HHI", ridx, len(gids), len(r_links))
        buf += r_nodes_packed
        buf += r_links_packed
        total_nodes += len(gids)
        total_links += len(r_links)

    stats = {
        "regions": len(reg_sorted),
        "nodes": total_nodes,
        "links": total_links,
        "bytes": len(buf),
    }
    return bytes(buf), stats

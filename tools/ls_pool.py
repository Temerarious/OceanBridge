"""Our own pictures in a COPY of one of GTA VI's picture packs (.ttpf); the game's own file is only read.
A pack: 'RDS5' + table of pieces (file place / 256 | packing << 26 | address / 4096 << 30), then 'ETPF' + a record and a key per picture, then the data."""
import os
import struct
import sys

import numpy as np

KEYSTEP = 4                                          # ttdb_props_0_3: the lowest two bits of a key name the pack


def tools(vise_scripts):
    p = os.path.join(vise_scripts, 'stream-texture')
    if p not in sys.path:
        sys.path.insert(0, p)
    import ttpf
    return ttpf


def templates(ttpf, pool):
    """shape -> (record, pieces) of a stock picture of that shape"""
    out = {}
    for r in pool['records']:
        d = ttpf.descriptor_fields(r)
        s = d['format'], d['width'], d['height']
        if s in out or d['base'] is None or d['mode'] > 15 or d['depth'] != 1 or d['format'] not in (71, 72, 77, 78):
            continue
        lay = ttpf.Layout(d['width'], d['height'], d['mips'], d['format'], ttpf.tile_for_mode(d['mode']))
        out[s] = bytes(r), ttpf.template_pieces(pool, r, lay.size) or ttpf.level_pieces(lay), lay, d['mips']
    return out


_ORDER = {}


def tiled(lay, levels):
    """Layout.tiled with a remembered order of blocks: the same bytes, much faster"""
    k = tuple((l.across, l.down) for l in lay.levels), lay.element, lay.tile
    if k not in _ORDER:
        n = lay.size // lay.element
        src = []
        at = 0
        import ttpf
        for l in lay.levels:
            src.append(np.arange(at, at + l.across * l.down))
            at += l.across * l.down
        order = np.full(n, at)
        pat = (ttpf.PATTERNS_4K if lay.tile == 4096 else ttpf.PATTERNS_64K)[lay.element.bit_length() - 1]
        for l, s in zip(lay.levels, src):
            x, y = np.arange(l.across), np.arange(l.down)
            tx = np.array([ttpf._part(pat, int(v) + (l.tile_x if l.tail else 0), True) for v in x])
            ty = np.array([ttpf._part(pat, int(v) + (l.tile_y if l.tail else 0), False) for v in y])
            place = tx[None] | ty[:, None]
            if not l.tail:
                place = place + l.offset + ((y // lay.tile_down)[:, None] * (l.stored_across // lay.tile_across) + (x // lay.tile_across)[None]) * lay.tile
            order[(place // lay.element).ravel()] = s
        _ORDER[k] = order
    a = np.frombuffer(b''.join(levels), np.uint8).reshape(-1, lay.element)
    return np.concatenate([a, np.zeros((1, lay.element), np.uint8)])[_ORDER[k]].tobytes()


def encode(ttpf, image, tpl):
    rec, pieces, lay, mips = tpl
    d = ttpf.descriptor_fields(rec)
    if image.size != (d['width'], d['height']):
        from PIL import Image
        image = image.resize((d['width'], d['height']), Image.LANCZOS)
    kind = 'BC1' if d['format'] in (71, 72) else 'BC3'
    return tiled(lay, [ttpf._compress_bc(l, kind) for l in ttpf._mip_chain(image, mips)])


def write(ttpf, src, dst, items):
    """items: [(key, record, pieces, data bytes)], keys rising and above the pack's last one"""
    P = ttpf.read_pool_directory(src)
    size = os.path.getsize(src)
    assert items[0][0] > P['keys'][-1] and all(a[0] < b[0] for a, b in zip(items, items[1:])) and P['count'] + len(items) <= 0x8000
    f = open(src, 'rb')
    head = f.read(16)
    words = np.frombuffer(f.read(P['chunk_count'] * 8), '<u8').copy()
    page = 256
    n = P['count']
    count = len(words) + sum(len(i[2]) for i in items)
    etpf = (24 + (count - 1) * 8 + 255) // 256 * 256
    grow = len(items) * 24
    grow += -grow % page                              # what lies behind the list keeps its place within 256
    shift = etpf - P['etpf'] + grow
    assert shift % page == 0
    low = np.uint64(0x3FFFFFF)
    body = words.copy()
    body[1:] += np.uint64(shift // page)              # the first piece holds the list itself
    body[0] = (body[0] & ~low) | np.uint64(etpf // page)
    va, at = P['virtual_size'], size + shift
    end = int(words[-1])
    new, recs = [], b''
    for key, rec, pieces, data in items:
        r = bytearray(rec)
        w = struct.unpack_from('<I', r, 8)[0]
        struct.pack_into('<I', r, 8, (w & ~0x1FFFFF) | va // 4096)
        recs += bytes(r)
        assert sum(pieces) == len(data) and len(data) % 4096 == 0
        for p in pieces:
            new.append(at // 256 | (va // 4096) << 30)
            at, va = at + p, va + p
    assert va // 4096 <= 0x1FFFFF and at // 256 <= 0x3FFFFFF
    new.append(at // 256 | (va // 4096) << 30 | (end & ~((1 << 52) - 1)) | (end & (15 << 26)))
    table = np.concatenate([body[:-1], np.array(new, '<u8')]).astype('<u8')
    assert len(table) == count
    sw = struct.unpack_from('<Q', head, 8)[0]
    f.seek(P['etpf'])
    eh = bytearray(f.read(16))
    struct.pack_into('<I', eh, 8, n + len(items))
    R, K = f.read(n * 16), f.read(n * 8)
    with open(dst + '.part', 'wb') as o:
        o.write(head[:4] + struct.pack('<IQ', count, (sw & ~0x00FFFFFFFFFFFFFF) | va) + table.tobytes())
        o.write(b'\0' * (etpf - o.tell()))
        o.write(bytes(eh) + R + recs + K + np.array([i[0] for i in items], '<u8').tobytes())
        here = o.tell()
        keep = P['etpf'] + 16 + n * 24
        o.write(b'\0' * 0)
        gap = keep + shift - here                     # zeroes between the list and what followed it: put behind it instead
        first_end = P['chunks'][0]['end']
        o.write(f.read(first_end - keep) + b'\0' * gap)
        assert o.tell() == first_end + shift
        while True:
            b = f.read(1 << 24)
            if not b:
                break
            o.write(b)
        assert o.tell() == size + shift
        for i in items:
            o.write(i[3])
        assert o.tell() == at
    os.replace(dst + '.part', dst)
    return at


def check(ttpf, src, dst, items):
    """the copy read back: every stock picture has its old bytes, every new one ours"""
    A, B = ttpf.read_pool_directory(src), ttpf.read_pool_directory(dst)
    assert B['keys'][:A['count']] == A['keys'] and B['records'][:A['count']] == A['records'] and len(B['keys']) == A['count'] + len(items)
    a, b = open(src, 'rb'), open(dst, 'rb')
    rng = np.random.default_rng(1)
    for i in [1, 2, A['chunk_count'] - 2, *rng.integers(1, A['chunk_count'] - 1, 1500).tolist()]:
        x, y = A['chunks'][i], B['chunks'][i]
        assert (x['va'], x['size'], x['codec'], x['pad'], x['end'] - x['off']) == (y['va'], y['size'], y['codec'], y['pad'], y['end'] - y['off']), i
        a.seek(x['off'])
        b.seek(y['off'])
        assert a.read(x['end'] - x['off']) == b.read(y['end'] - y['off']), i
    by = {c['va']: c for c in B['chunks']}
    for k, _, pieces, data in items:
        va = ttpf.descriptor_fields(B['records'][B['index_of'][k]])['base']
        b.seek(by[va]['off'])
        assert b.read(len(data)) == data
    return 'copy checked: stock pictures unchanged, %d new' % len(items)

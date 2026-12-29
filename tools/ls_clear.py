"""moves single props of the game out of the way: writes changed copies of its placement files for mods/stream (the game's own archives stay as they are; AtlasVILoader takes them by number)
ls_clear.py <folder with the unpacked placement files> <out>"""
import glob, os, struct, sys
sys.path.insert(0, os.environ['OB_REF'] + '/ref/map_tools/AtlasVI/source/builder')
from formats import resource, contents
GONE = {0x269eba196466bbba: [(0xCAE8C5C9360B9945, -6865.22, 5329.65),      # street lamp of the freeway below that reached up through the way back
                             (0xCAE8C5C9360B9945, -6683.76, 5344.09)]}     # street lamp in the middle of the exit's mouth
src, out = sys.argv[1:3]
os.makedirs(out, exist_ok=True)
for num, L in GONE.items():
    b = bytearray(open(glob.glob(f'{src}/*{num:016x}.#map')[0], 'rb').read())
    for model, x, y in L:
        n, k = 0, struct.pack('<Q', model)
        i = b.find(k)
        while i >= 0:
            p = struct.unpack_from('<3f', b, i + 0x18)
            if abs(p[0] - x) < .1 and abs(p[1] - y) < .1:
                struct.pack_into('<f', b, i + 0x20, -150.0)
                n += 1
            i = b.find(k, i + 8)
        assert n == 1, n
    f = f'{out}/hash_{num:016x}.zmap'
    open(f, 'wb').write(resource(b, b'', 0, 3))
    assert contents(open(f, 'rb').read())[:len(b)] == b
    print(f, os.path.getsize(f))

"""The mean colour of every GTA V picture that Los Santos models use from a shared dictionary -> <work>/colours.json {name: [r, g, b, share that is not see-through]}

usage: ls_colours.py <openrage> <GTA V folder> <work folder>"""
import concurrent.futures as cf
import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def lost(p):
    import ls_rage9 as L
    try:
        g, _ = L.read_glb(p)
    except Exception:
        return []
    return [m.get('name', '').lower() for m in g.get('materials', []) if not m.get('pbrMetallicRoughness', {}).get('baseColorTexture')]


def colour(p):
    import numpy as np
    from PIL import Image
    px = np.asarray(Image.open(p).convert('RGBA').resize((32, 32)), float).reshape(-1, 4)
    on = px[:, 3] > 77
    return [round(float(v), 1) for v in (px[on, :3].mean(0) if on.any() else [0, 0, 0])] + [round(float(on.mean()), 3)]


if __name__ == '__main__':
    import convert_ls_rage9 as C
    exe, gtav, work = sys.argv[1:4]
    t0 = time.time()
    index = json.load(open(HERE + '/gtav_textures.json'))['names']
    with cf.ProcessPoolExecutor(8) as ex:
        names = {n for l in ex.map(lost, [e.path for e in os.scandir(work + '/glb')], chunksize=64) for n in l}
    dicts = sorted({index[n][0] for n in names if n in index})
    print(f'[{time.time() - t0:4.0f}s] {len(names)} names, {sum(n in index for n in names)} known, in {len(dicts)} dictionaries', flush=True)

    def unpack(p):
        d = os.path.join(work, 'ytd', hashlib.sha1(p.encode()).hexdigest()[:16])
        if not os.path.exists(d + '/done'):
            os.makedirs(d, exist_ok=True)
            C.sh([exe, '--game', gtav, 'textures', p, '--export', d, '--png'])
            open(d + '/done', 'w').close()
        return d
    files = {}
    with cf.ThreadPoolExecutor(8) as th:
        for p, d in zip(dicts, th.map(unpack, dicts)):
            for f in os.listdir(d):
                n = f[:-4].lower()
                if f.lower().endswith('.png') and n in names and index.get(n, [''])[0] == p:
                    files[n] = os.path.join(d, f)
    print(f'[{time.time() - t0:4.0f}s] {len(files)} pictures', flush=True)
    with cf.ProcessPoolExecutor(8) as ex:
        out = dict(zip(files, ex.map(colour, files.values(), chunksize=16)))
    json.dump(out, open(work + '/colours.json', 'w'))
    print(f'[{time.time() - t0:4.0f}s] done')

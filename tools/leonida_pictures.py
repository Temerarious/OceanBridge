"""Colour pictures of the solid, repeating materials in the catalog -> <folder>/<key>.png and <folder>/materials.json, plus sheets to look at.

usage: leonida_pictures.py <VISE scripts> <openrage.exe> <GTA VI folder> <catalog.json> <folder>"""
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image, ImageDraw

if __name__ == '__main__':
    vise, exe, game, cat, out = sys.argv[1:6]
    sys.path.insert(0, vise + '/stream-texture')
    import ttpf
    t0 = time.time()
    os.makedirs(out, exist_ok=True)
    best = {}
    for j in json.load(open(cat)):
        if j['kind'] == 0 and (j['repeat'] or 0) > 1.3 and .3 < j['metres'] < 14:
            best.setdefault(j['dif'][0], j)             # the most used set of a colour picture
    at = {}
    for p in glob.glob(game + '/data/ttdb/*/*.ttpf'):
        d = ttpf.read_pool_directory(p)
        for k in best:
            if k in d['index_of'] and k not in at:
                at[k] = p, d['index_of'][k], ttpf.descriptor_fields(d['records'][d['index_of'][k]])

    def take(k):
        f = f'{out}/{k:016X}.png'
        if not os.path.exists(f):
            with tempfile.TemporaryDirectory() as t:
                subprocess.run([exe, 'ttpf', at[k][0], '-o', t, '--from', str(at[k][1]), '--count', '1', '--max-side', '256'], capture_output=True, timeout=30)
                got = glob.glob(t + '/*.png')
                if not got:
                    return None
                shutil.copy(got[0], f)
        return k
    with ThreadPoolExecutor(8) as th:
        have = [k for k in th.map(take, at) if k]
    rows = []
    for k in have:
        a = np.asarray(Image.open(f'{out}/{k:016X}.png').convert('RGB'), float)
        if min(a.shape[:2]) < 16:
            continue
        inside = (np.abs(np.diff(a, axis=0)).mean() + np.abs(np.diff(a, axis=1)).mean()) / 2 + 1.5
        seam = max(np.abs(a[0] - a[-1]).mean(), np.abs(a[:, 0] - a[:, -1]).mean()) / inside
        s = np.asarray(Image.fromarray(a.astype(np.uint8)).resize((8, 8), Image.BOX), float)
        j = best[k]
        rows.append(dict(j, key=f'{k:016X}', seam=round(float(seam), 2), blotch=round(float(s.std((0, 1)).max()), 1), mean=a.mean((0, 1)).round(1).tolist(), std=round(float(a.std((0, 1)).mean()), 1), side=at[k][2]['width']))
    print(len(best), 'candidates', len(have), 'pictures', round(time.time() - t0, 1), 's')
    good = [r for r in rows if r['seam'] < 3.0 and r['blotch'] < 32]
    good.sort(key=lambda r: (np.ptp(r['mean']) > 28, sum(r['mean'])))
    json.dump(good, open(out + '/materials.json', 'w'))
    print(len(good), 'without seams')
    for s in range(0, len(good), 192):
        g = good[s:s + 192]
        S = Image.new('RGB', (16 * 100, -(-len(g) // 16) * 112))
        D = ImageDraw.Draw(S)
        for i, r in enumerate(g):
            x, y = i % 16 * 100, i // 16 * 112
            S.paste(Image.open(f'{out}/{r["key"]}.png').convert('RGB').resize((98, 98)), (x, y))
            D.text((x + 1, y + 99), f'{s + i} {r["metres"]:.1f}m x{r["uses"]}', fill='white')
        S.save(f'{out}/sheet{s // 192}.jpg', quality=88)

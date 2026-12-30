"""Replaces grass-shader vegetation hashes in tile manifests with rebuilt cut-out drawable hashes (plantcut.json)."""
import json
import re
import sys

N = {k.upper(): v for k, v in json.load(open("plantcut.json")).items()}
t = c = 0
for f in sys.argv[1:]:
    s = open(f).read()
    o = []
    for l in s.split("\n"):
        m = re.search(r'"visual_hash64":"(\w+)"', l)
        if m:
            t += 1
            e = N.get(m[1].upper())
            if e:
                c += 1
                l = l.replace(m[1], e["hash"])
                l = re.sub(r'"low":-?[\d.]+', f'"low":{e["low"]:.3f}', l)
            if '"plant"' not in l:
                l = re.sub(r'("solid":[01],)', r'\1"plant":1,', l)
        o.append(l)
    n = "\n".join(o)
    json.loads(n)
    open(f, "w", newline="").write(n)
print("plants", t, "swapped", c)

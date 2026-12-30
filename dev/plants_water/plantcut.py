"""Rebuilds low-foliage models (grass shader 3b0cbedb, which is not drawn on single objects)
as lsv_*.zdr using the cut-out building material with the same geometry and textures.

Usage: plantcut.py <out_folder>
Requires OB_BASE_DIR and OB_REF environment variables.
"""
import csv
import glob
import json
import os
import struct
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

H = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(H))
sys.path.insert(0, os.path.join(REPO, "tools"))

R = os.environ["OB_REF"]
V = os.path.join(R, "ref", "VISE", "scripts")
G = os.environ["OB_BASE_DIR"]
WORK = os.environ.get("OB_WORK_DIR", H)
out = sys.argv[1]
os.makedirs(out, exist_ok=True)
os.makedirs(os.path.join(WORK, "glb6"), exist_ok=True)
os.chdir(WORK)

import ls_rage9 as L

DW, ZDR = L.tools(V)
sys.path.insert(0, os.path.join(V, "stream-prop"))
import convert_ls_rage9 as C
import map_types
import rhash

X = glob.glob(os.path.join(REPO, "tools", "openrage", "*", "openrage.exe"))[0]
cat = {r[0]: r for r in csv.reader(open("catalogue_vegetation.csv"))}
names = sorted(os.path.basename(f)[:-4] for f in glob.glob("raw6/*.#dr"))
where = {}
for d in ("grass", "bushes", "crops"):
    for n in names:
        where.setdefault(n, []).append(
            f"{G}/levels.rpf/levels/americas/vegetation/{d}/{cat[n][6]}.rpf/{n}.#dr"
        )


def glb(n):
    f = f"glb6/{n}.glb"
    for w in where[n]:
        if os.path.exists(f) and os.path.getsize(f):
            return f
        subprocess.run([X, "--game", G, "model", w, "--export", f], capture_output=True, stdin=subprocess.DEVNULL)
    return f if os.path.exists(f) else None


with ThreadPoolExecutor(6) as ex:
    files = dict(zip(names, ex.map(glb, names)))
print("no shape for", [n for n in names if not files[n]])

donors = []
for f in sorted(glob.glob(os.path.join(REPO, "tools", "donors_ls6", "*.#dr"))):
    for wide in (False, True):
        try:
            d = L.Donor(f, DW, ZDR, wide)
        except Exception:
            continue
        if d.cuts:
            donors.append(d)

T = json.load(open("cut_entry.json"))
C0 = bytearray(open(os.path.join(REPO, "tools", "donors_ls6", "plain_consts.bin"), "rb").read())
for i, v in [*((int(i), v) for i, v in T["numbers"].items()), (40, 1.0), (41, 1.0), (42, 1.0), (29, 1.0), (27, 0.35)]:
    struct.pack_into("<f", C0, 4 * i, v)

types = []
new = {}


def keys(n):
    b = open(f"raw6/{n}.#dr", "rb").read()
    size = L.system_size(b, ZDR)
    r = ZDR.Resource(b, size)
    d = ZDR.Drawable(r)
    sl = r.sp(d.group + 16)
    o = {}
    for i in range(d.shader_count):
        t = DW.texture_records(r, r.sp(sl + i * 8))
        k = {}
        for s, v in ((L.DIFFUSE, "dif"), (L.SPECULAR, "spec"), (L.BUMP, "bump")):
            if t.get(s) is not None:
                k[v] = (struct.unpack_from("<Q", r.sys, t[s] + 8)[0], struct.unpack_from("<I", r.sys, t[s] - 8)[0])
        o[f'{k["dif"][0]:016x}'] = k
    return o


for n in names:
    if not files[n]:
        continue
    K = keys(n)
    g, blob = L.read_glb(files[n])
    M = []
    for m in g["meshes"]:
        for p in m["primitives"]:
            A = p["attributes"]
            pos, nrm, uv = (L.accessor(g, blob, A[a]).astype(float) for a in ("POSITION", "NORMAL", "TEXCOORD_0"))
            tri = L.accessor(g, blob, p["indices"]).astype(np.int64).reshape(-1, 3)
            k = K[g["materials"][p["material"]]["name"].lower()]
            sides = []
            for s in (1, -1):
                q, m_, t, tr = L.fit_uvs(pos, nrm * s, uv, tri)
                sides.append((q, m_ * s, t, tr))
            a, b = sides
            tr = np.concatenate([a[3], b[3] + len(a[0])])
            M.append((
                dict(dif=k["dif"], spec=k.get("spec", T["spec"]), bump=k.get("bump", T["bump"]),
                     detail=tuple(T["detail"]), consts=bytes(C0), cut=True),
                L.NMesh(np.concatenate([a[0], b[0]]), np.concatenate([a[1], b[1]]), np.concatenate([a[2], b[2]]), tr),
            ))
    M.sort(key=lambda x: -len(x[1].tris))
    ok = [d for d in donors if len(d.cuts) >= len(M)]
    if not ok:
        print("no donor for", n, len(M))
        continue
    d = min(ok, key=lambda d: (d.geometries, len(d.data)))
    raw = L.build(d, M, dict(consts=bytes(C0)), DW, ZDR)
    name = "lsv_" + n[4:]
    open(f"{out}/{name}.zdr", "wb").write(raw)
    q = np.concatenate([m.p for _, m in M])
    types.append((name, q.min(0).tolist(), q.max(0).tolist()))
    new[cat[n][8].upper().replace("0X", "0x")] = dict(
        hash=f"0x{rhash.mm3_64(name):016X}", name=name, low=round(float(q[:, 2].min()), 3)
    )
    print(name, "parts", len(M), "triangles", sum(len(m.tris) for _, m in M), "KB", len(raw) >> 10)

donor_typ = os.path.join(WORK, "donor", "am_electronics.#typ")
open(os.path.join(out, "ls_plants.ztyp"), "wb").write(
    C.archetypes(map_types, open(donor_typ, "rb").read(), "prop_am_camera_action_01a", types, 300.0)
)
json.dump(new, open("plantcut.json", "w"), indent=0)
print(len(new), "of", len(names))

"""Camera points that stand in the open: on a road, clear of every model and of the land, with free sight to what they look at.

    python open_spots.py VISE_SCRIPTS NAME X Y [Z [SIZE]]     a line for look.py that looks at this place
    python open_spots.py VISE_SCRIPTS --file places.txt       the same for many places (NAME X Y [Z [SIZE]] on each line)
    python open_spots.py VISE_SCRIPTS --check views.txt       tells which views of such a file are not in the open

SIZE is how far the thing reaches round its middle, for whole buildings: its front may then hide the middle.
Places without a good spot are named on stderr and left out: never look from an unchecked point.
"""
import functools
import json
import math
import os
import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path[:0] = [str(HERE.parent), str(HERE.parents[2] / "tools")]
import look  # noqa: E402
import ls_drawn as D  # noqa: E402

BASE = Path(os.environ.get("LOCALAPPDATA", ".")) / "Programs" / "VIbe" / "bases" / "vibe-2.0"
LISTS, STREAM = BASE / "plugins" / "gta6-ocean-bridge" / "addons", BASE / "mods" / "stream" / "addon"
NEAR = ("lsc", "lse", "lsx", "lsb", "lsl")            # the near versions of city, countryside, bridge and land
EYE, CLEAR, REACH = 2.2, 1.5, 260.0            # metres: camera above the road, free room round it, how far models are looked at
TREE, BUSH = 13.0, 4.0                         # metres kept from their middle: they are the game's own models, their shape is not known here
FACING = .9                                    # so many of the surfaces in sight must show their outer side


def hits(at, ways, tris):
    """for each way (unit vector) from point `at`: (distance to the nearest triangle or inf, does it show its outer side)"""
    far, outer = np.full(len(ways), np.inf), np.ones(len(ways), bool)
    if not len(tris):
        return far, outer
    a, e1, e2 = tris[:, 0], tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]
    n, s = np.cross(e1, e2), at - a
    q = np.cross(s, e1)
    t2 = np.einsum("ij,ij->i", e2, q)
    for i, w in enumerate(ways):
        det = -(n @ w)
        with np.errstate(divide="ignore", invalid="ignore"):
            u, v, t = np.einsum("ij,ij->i", s, np.cross(w, e2)) / det, (q @ w) / det, t2 / det
            ok = (np.abs(det) > 1e-9) & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-3)
        if ok.any():
            k = np.flatnonzero(ok)[np.argmin(t[ok])]
            far[i], outer[i] = t[k], det[k] > 0
    return far, outer


def ball(n=90):
    """n ways spread evenly in all directions"""
    k = np.arange(n) + .5
    z, turn = 1 - 2 * k / n, np.pi * (1 + 5 ** .5) * k
    r = np.sqrt(1 - z * z)
    return np.stack([r * np.cos(turn), r * np.sin(turn), z], 1)


def trouble(at, tris):
    """why this point is no good for a camera, or '' when it stands in the open"""
    far, outer = hits(at, ball(), tris)
    if far.min() < CLEAR:
        return f"something {far.min():.1f} m away"
    down, up_side = hits(at, np.array([[0., 0, -1]]), tris)
    if not down[0] < 12 or not up_side[0]:
        return "no ground below"
    seen = np.isfinite(far)
    if outer[seen].mean() < FACING:
        return f"inside something: {100 * (1 - outer[seen].mean()):.0f}% of what it sees are back sides"
    return ""


def aim(at, to):
    """yaw and pitch from one point to another, as look.py wants them"""
    d = np.asarray(to, float) - at
    return math.degrees(math.atan2(d[1], d[0])), math.degrees(math.atan2(d[2], math.hypot(d[0], d[1])))


def leaves(at, to, plants):
    """whether a tree or bush (n x 4: place, how far off it is drawn) is right at the camera or stands before what it looks at"""
    if not len(plants):
        return False
    tree = plants[:, 3] > 100
    d = plants[:, :2] - at[:2]
    far = np.hypot(*d.T)
    if (far < np.where(tree, TREE, BUSH)).any():
        return True
    if to is None:
        return False
    way = np.asarray(to[:2], float) - at[:2]
    long = np.hypot(*way)
    along, beside = d @ way / long, np.abs(d @ [-way[1], way[0]]) / long
    return bool((tree & (along > 0) & (along < min(long - 1, 40)) & (beside < 4)).any())


class Map:
    def __init__(self, vise):
        import ls_rage9
        self.tools = ls_rage9.tools(vise)
        import rhash
        self.props = {}
        for f in sorted(LISTS.glob("*.json")):
            for p in json.loads(f.read_text("utf-8")).get("props", []):
                if p["name"][:3] in NEAR and not p["name"].startswith(("lsland_f", "lsland_h", "lsland_g")):
                    self.props[p["name"]] = self.props[rhash.joaat(p["name"])] = p
        self.files = {}
        for folder in ("lscity", "lsrest", "lsshared", "lsbridge", "lsland"):
            for f in (STREAM / folder).iterdir():
                if f.suffix == ".zdr" and f.stem in self.props:
                    self.files.setdefault(f.stem, f)
                elif f.suffix == ".zdd":
                    raw = f.open("rb").read(1 << 16)[16:]
                    at = struct.unpack_from("<Q", raw, 0x20)[0] - 0x50000000
                    for i in range(struct.unpack_from("<H", raw, 0x38)[0]):
                        k = struct.unpack_from("<I", raw, at + 4 * i)[0] if at + 4 * i + 4 <= len(raw) else None
                        if k in self.props:
                            self.files.setdefault(self.props[k]["name"], f)
        rows = [(p["x"], p["y"], p["z"], p.get("stream", 0)) for d in ("plants", "plants_street", "plants_cayo") for f in (LISTS / d).glob("*.json")
                for p in json.loads(f.read_text("utf-8")).get("props", [])]
        self.plants = np.array(rows, float).reshape(-1, 4)
        self.nodes = self.roads()

    @functools.lru_cache(400)
    def models(self, path):
        return {k: [t.astype(np.float32) for t, _, _, solid in v if solid and len(t)] for k, v in D.models(str(path), *self.tools).items()}

    @functools.lru_cache(40)
    def around(self, cx, cy):
        import rhash
        out = [np.zeros((0, 3, 3))]
        for name, f in self.files.items():
            p = self.props[name]
            if math.hypot(p["x"] - cx, p["y"] - cy) < REACH + 420:
                m = self.models(f)
                for t in m.get(name) or m.get(rhash.joaat(name)) or []:
                    t = t.astype(float) + [p["x"], p["y"], p["z"]]
                    c = t.mean(1)
                    out.append(t[np.hypot(c[:, 0] - cx, c[:, 1] - cy) < REACH + 60])
        return np.concatenate(out)

    def tris(self, at):
        return self.around(round(at[0] / 100) * 100, round(at[1] / 100) * 100)

    def green(self, at):
        return self.plants[np.abs(self.plants[:, :2] - at[:2]).max(1) < 60]

    def roads(self):
        """every point of the road network"""
        d, out = (BASE / "plugins" / "gta6-ocean-bridge" / "ls_paths.bin").read_bytes(), []
        o = 12
        for _ in range(struct.unpack_from("<I", d, 8)[0]):
            n, links = struct.unpack_from("<HI", d, o + 2)
            out.append(np.frombuffer(d, "V20", n, o + 8).view("<f4").reshape(-1, 5)[:, :3])
            o += 8 + 20 * n + 12 * links
        return np.concatenate(out).astype(float)

    def spot(self, x, y, z=None, size=2.5, near=6.0, far=70.0):
        """(point, yaw, pitch) on a road with free sight to the place, or None"""
        if z is None:
            down = hits(np.array([x, y, 500.0]), np.array([[0., 0, -1]]), self.tris((x, y)))[0][0]
            if not np.isfinite(down):
                return None
            z = 500 - down + 1.5
        to = np.array([x, y, z])
        d = np.hypot(*(self.nodes[:, :2] - to[:2]).T)
        for i in np.argsort(np.abs(d - 18 - size)):
            if not near <= d[i] - size <= far:
                if abs(d[i] - 18 - size) > far:
                    break
                continue
            at = self.nodes[i] + [0, 0, EYE]
            way = (to - at) / np.linalg.norm(to - at)
            tris = self.tris(at)
            if hits(at, way[None], tris)[0][0] < np.linalg.norm(to - at) - size - .5 or trouble(at, tris) or leaves(at, to, self.green(at)):
                continue
            return at, *aim(at, to)
        return None


def main(args):
    m, rest = Map(args[0]), args[1:]
    if rest[0] == "--check":
        bad = 0
        for l in Path(rest[1]).read_text("utf-8").splitlines():
            if l.strip():
                name, v = look.parse_view(l.split())
                at = np.array(v[:3])
                why = trouble(at, m.tris(v)) or ("a plant right at it" if leaves(at, None, m.green(at)) else "")
                bad += bool(why)
                print(name, why or "in the open")
        return 1 if bad else 0
    rows = [l.split() for l in Path(rest[1]).read_text("utf-8").splitlines() if l.strip()] if rest[0] == "--file" else [rest]
    for name, *n in rows:
        got = m.spot(*map(float, n))
        if got is None:
            print(f"{name}: no open spot on a road sees it", file=sys.stderr)
            continue
        at, yaw, pitch = got
        print(name, *(f"{v:.1f}" for v in (*at, yaw, pitch)), 65, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

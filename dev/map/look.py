"""Look at exact places of the map in the running game, change pieces and look again, without a restart.

    python look.py serve OUT_DIR [--limit 1800]      starts the game and keeps it until `stop`; run it in the background
    python look.py view NAME X Y Z YAW PITCH FOV     a picture from that point: OUT_DIR/NAME.png (several: --file views.txt, one per line)
    python look.py clock HOUR MINUTE                 the time of day, which then stands still
    python look.py reload PIECE...                   read these pieces from their files again, once their files have been changed
    python look.py free X Y Z                        gives the camera and the player back, standing at that point
    python look.py stop

Yaw 0 looks along +x and grows to the left; pitch below 0 looks down. The game takes over the screen.
`serve` copies the player's saves first and puts them back afterwards, and ends only the game it started itself.
Settings that differ per computer come from the environment, as in test_drive.py.
"""
import re
import collections
import ctypes
import ctypes.wintypes as wt
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_drive as T  # noqa: E402

MOD = T.BASE / "plugins" / "gta6-ocean-bridge"
STATE = MOD / "look.json"                      # which game `serve` started, and where its pictures go
LOG = MOD / "ocean_bridge.log"                 # gets a "started" line once the game loads the world
FADE_IN = 35.0                                 # seconds after the start in which the game still moves the camera itself
SETTLE = 3.0                                   # seconds for sharp pictures and light after the last piece stands


def turned_away(log):
    """what the game had no room for: {folder: number} as lines, and the kinds of files that are full; such models never show, and nothing else tells"""
    away = collections.Counter(m.replace("\\", "/").rsplit("/", 2)[-2] for m in re.findall(r"sync_error\] (.+?) \(Register", log))
    full = [k for line in log.splitlines() if "pool headroom" in line for k, n in re.findall(r"(\w+)=(\d+)/\d+ free", line) if n == "0"]
    return [f"TURNED AWAY BY THE GAME: {n} files of {k}" for k, n in sorted(away.items())] + [f"FULL: no room for another {k}" for k in full]


def parse_view(words):
    """name and the numbers of one view; says plainly what is wrong with it"""
    if len(words) != 7:
        raise ValueError(f"a view needs a name and 6 numbers, not {len(words)} words: {' '.join(words)}")
    name, numbers = words[0], [float(w) for w in words[1:]]
    if not name.replace("-", "").replace("_", "").isalnum():
        raise ValueError(f"not a plain name for a picture: {name}")
    if not 1 <= numbers[5] <= 130:
        raise ValueError(f"field of view must be 1 to 130, not {numbers[5]}")
    return name, numbers


def answer(text, number):
    """what the loader wrote about view `number`: 'ready', 'late' or None (nothing yet, or about an older one)"""
    words = text.split()
    return words[1] if len(words) == 2 and words[0] == str(number) else None


def send(lines, wait=10.0):
    """hands commands to the loader and waits until it has taken them"""
    path = MOD / "cmd.txt"
    end = time.time() + wait
    while path.exists() and time.time() < end:
        time.sleep(0.05)
    tmp = MOD / "cmd.tmp"
    tmp.write_text("\n".join(lines) + "\n", "utf-8")
    os.replace(tmp, path)
    while path.exists():
        if time.time() > end:
            raise SystemExit("The mod did not take the command: is the game in the world yet?")
        time.sleep(0.05)


def write_state(**state):
    """in one step, so that a command never reads half of it"""
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state), "utf-8")
    os.replace(tmp, STATE)


def in_the_world(limit=120.0):
    """waits until the game shows the world and leaves the camera alone; -> what `serve` wrote about it"""
    end = time.time() + limit
    while time.time() < end:
        state = json.loads(STATE.read_text("utf-8")) if STATE.exists() else {}
        if state.get("since") and time.time() >= state["since"] + FADE_IN:
            return state
        time.sleep(0.5)
    raise SystemExit("The game is not in the world yet.")


def starts(text):
    """how often the mod has started, by its log"""
    return text.count(" started (loader=")


def press_enter(pid):
    """Enter for the title screen, only while the game that `serve` started is in front"""
    user, owner = ctypes.windll.user32, wt.DWORD()
    user.GetForegroundWindow.restype = wt.HWND
    user.GetWindowThreadProcessId(wt.HWND(user.GetForegroundWindow()), ctypes.byref(owner))
    if owner.value != pid:
        return False
    user.keybd_event(0x0D, 0x1C, 0, 0)
    time.sleep(0.12)
    user.keybd_event(0x0D, 0x1C, 2, 0)
    return True


def look(name, numbers, state):
    number = int(time.time() * 10) % 100000000
    send([f"view {' '.join(f'{n:g}' for n in numbers)} {number}"])
    note, end, got = MOD / "view.txt", time.time() + 60, None
    while time.time() < end and not got:
        got = answer(note.read_text("utf-8"), number) if note.exists() else None
        time.sleep(0.1)
    time.sleep(SETTLE)
    hwnd = T.window_of(state["pid"])
    out = Path(state["out"]) / f"{name}.png"
    ok = bool(hwnd) and T.picture(hwnd, out)
    print(name, got or "no answer", out if ok else "NO PICTURE", flush=True)
    return got == "ready" and ok


def serve(out, limit):
    if T.running():
        sys.exit("The game is already running: nothing started.")
    if out.exists():
        sys.exit(f"{out} exists already: choose a new folder.")
    if not os.environ.get("VIbe_GAME_DIR"):
        sys.exit("Set VIbe_GAME_DIR first.")
    saves = next(T.DATA.glob("*/saves"))
    out.mkdir(parents=True)
    kept = out / "saves-before"
    shutil.copytree(saves, kept)
    stop = MOD / "look.stop"
    for old in (stop, MOD / "view.txt", MOD / "cmd.txt"):
        old.unlink(missing_ok=True)
    env = dict(os.environ, VIbe_LOG="info", NO_COLOR="1")
    env.setdefault("VIbe_DATA_DIR", str(T.DATA))
    env.setdefault("VIbe_CACHE_DIR", str(T.ROAMING / "cache" / "bases" / "vibe-2.0"))
    def count():
        return starts(LOG.read_text("utf-8", "ignore")) if LOG.exists() else 0

    start, before, inside, pressed = time.time(), count(), False, time.time()
    game = subprocess.Popen([str(T.BASE / "VIbe.exe")], cwd=T.BASE, env=env)
    write_state(pid=game.pid, out=str(out))
    try:
        while game.poll() is None and not stop.exists() and time.time() - start < limit:
            time.sleep(0.5)
            if not inside and time.time() - pressed >= 5:      # the title screen waits for a key
                inside, pressed = count() != before, time.time()
                if inside:
                    write_state(pid=game.pid, out=str(out), since=time.time())
                    print(f"in the world after {time.time() - start:.0f} s", flush=True)
                    for line in turned_away((T.BASE / "vise.log").read_text("utf-8", "ignore")):
                        print(line, flush=True)
                elif time.time() - start > 15:
                    press_enter(game.pid)
        code = game.poll()
    finally:
        if game.poll() is None:
            game.terminate()
            game.wait(timeout=30)
        time.sleep(2)
        T.put_back(kept, saves, out / "saves-of-the-run")
        STATE.unlink(missing_ok=True)
        stop.unlink(missing_ok=True)
    print("ended by itself with code" if code is not None else "ended on request or by the time limit", code)
    return 0 if code in (None, 0) else 1


def main(args):
    if not args or args[0] not in ("serve", "view", "clock", "reload", "free", "stop"):
        sys.exit(__doc__)
    what, rest = args[0], args[1:]
    if what == "serve":
        limit = float(rest[rest.index("--limit") + 1]) if "--limit" in rest else 1800
        return serve(Path(rest[0]), limit)
    if not STATE.exists():
        sys.exit("No game was started with `serve`.")
    if what == "stop":
        (MOD / "look.stop").touch()
        return 0
    state = in_the_world()
    if what == "view":
        lines = Path(rest[1]).read_text("utf-8").splitlines() if rest[0] == "--file" else [" ".join(rest)]
        views = [parse_view(l.split()) for l in lines if l.strip() and not l.startswith("#")]
        if views and not (Path(state["out"]) / "warm-up.png").exists():
            look("warm-up", views[0][1], state)               # the first picture after a start shows another place: never use it
        return 0 if all([look(n, v, state) for n, v in views]) else 1
    if what == "free":
        x, y, z = map(float, rest)
        send(["view_off", f"warp_xyz {x:g} {y:g} {z:g}"])
    else:
        send([" ".join([what, *rest])])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

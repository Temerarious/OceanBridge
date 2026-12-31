"""Fly a VIrage route through the installed map and say plainly whether it passed.

    python test_drive.py ROUTE OUT_DIR [--every 3] [--limit 900]

It takes over the screen. The run fails when the loader refuses a file, the game crashes or ends
with an error, or no report is written. The player's saves are copied first and put back afterwards.
Settings that differ per computer come from the environment (VIbe_GAME_DIR and the like).
"""
import argparse
import ctypes
import ctypes.wintypes as wt
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

BASE = Path(os.environ["LOCALAPPDATA"]) / "Programs" / "VIbe" / "bases" / "vibe-2.0"
ROAMING = Path(os.environ["APPDATA"]) / "app.temerarious.vibe"
DATA = ROAMING / "data" / "bases" / "vibe-2.0"
RESULTS = BASE / "plugins" / "VIrage" / "results"
FLIGHT_LOG = BASE / "plugins" / "VIrage" / "VIrage.log"


# The flight tool ends with this when its frame times cannot be trusted, for example when other
# programs were busy. The map itself may still be fine, so it is a note and not a failure.
BAD_TIMING = 21


def read_loader_log(text):
    """Refused files and free places, from the last start in the loader's log."""
    out = {"failures": None, "free": {}}
    for m in re.finditer(r"failures=(\d+)", text):
        out["failures"] = int(m.group(1))
    lines = [l for l in text.splitlines() if "streaming pool headroom" in l]
    if lines:
        out["free"] = {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)/\d+ free", lines[-1])}
    return out


def verdict(exit_code, loader, crashed, reported):
    """Everything wrong with a run; empty when it passed."""
    bad = []
    if exit_code is None:
        bad.append("stopped by the time limit")
    elif exit_code not in (0, BAD_TIMING):
        bad.append(f"the game ended with code {exit_code}")
    if crashed:
        bad.append("a new entry in crashes.log")
    if loader["failures"] is None:
        bad.append("the loader did not say how many files it refused")
    elif loader["failures"]:
        bad.append(f"{loader['failures']} files refused")
    bad += [f"no free places left for {k}" for k, v in loader["free"].items() if v == 0]
    if not reported:
        bad.append("no drive report")
    return bad


def window_of(pid):
    found = []

    @ctypes.WINFUNCTYPE(ctypes.c_bool, wt.HWND, wt.LPARAM)
    def visit(hwnd, _):
        owner = wt.DWORD()
        ctypes.windll.user32.GetWindowThreadProcessId(hwnd, ctypes.byref(owner))
        if owner.value == pid and ctypes.windll.user32.IsWindowVisible(hwnd):
            found.append(hwnd)
        return True

    ctypes.windll.user32.EnumWindows(visit, 0)
    return found[0] if found else None


WIDEST = 1600                                   # pixels a kept picture is wide at most


def real_pixels():
    """Windows then tells true sizes. On a screen scaled to 200% it otherwise gives half of them, and a picture holds only the top left quarter."""
    user = ctypes.windll.user32
    user.SetProcessDpiAwarenessContext.argtypes = [ctypes.c_void_p]
    return bool(user.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)))        # each screen by itself, second version


def kept_size(w, h):
    return (w, h) if w <= WIDEST else (WIDEST, round(h * WIDEST / w))


def picture(hwnd, path):
    """The game's own window only, never the rest of the desktop."""
    from PIL import Image
    real_pixels()
    user, gdi = ctypes.windll.user32, ctypes.windll.gdi32
    for f in (user.GetWindowDC, gdi.CreateCompatibleDC, gdi.CreateCompatibleBitmap, gdi.SelectObject):
        f.restype = ctypes.c_void_p
    r = wt.RECT()
    user.GetWindowRect(wt.HWND(hwnd), ctypes.byref(r))
    w, h = r.right - r.left, r.bottom - r.top
    if w < 100 or h < 100:
        return False
    dc = ctypes.c_void_p(user.GetWindowDC(wt.HWND(hwnd)))
    mem = ctypes.c_void_p(gdi.CreateCompatibleDC(dc))
    bmp = ctypes.c_void_p(gdi.CreateCompatibleBitmap(dc, w, h))
    old = ctypes.c_void_p(gdi.SelectObject(mem, bmp))
    ok = user.PrintWindow(wt.HWND(hwnd), mem, 2)
    head = (ctypes.c_uint32 * 10)(40, w, ctypes.c_uint32(-h).value, 1 | 32 << 16)
    buf = ctypes.create_string_buffer(w * h * 4)
    gdi.SelectObject(mem, old)
    gdi.GetDIBits(mem, bmp, 0, h, buf, head, 0)
    gdi.DeleteObject(bmp)
    gdi.DeleteDC(mem)
    user.ReleaseDC(wt.HWND(hwnd), dc)
    if ok:
        Image.frombuffer("RGB", (w, h), buf, "raw", "BGRX", 0, 1).resize(kept_size(w, h), Image.LANCZOS).save(path)
    return bool(ok)


def running():
    out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq VIbe.exe", "/NH"], capture_output=True, text=True).stdout
    return "VIbe.exe" in out


def put_back(kept, saves, aside):
    """the saves are again exactly what was copied before the run; what the run saved itself goes to `aside`

    The game keeps every save under a new version and starts with the newest, so one left behind would be loaded next time."""
    for p in [p for p in saves.rglob("*") if p.is_file()]:
        n = p.relative_to(saves)
        if not (kept / n).exists():
            (aside / n).parent.mkdir(parents=True, exist_ok=True)
            shutil.move(p, aside / n)
    for d in sorted((d for d in saves.rglob("*") if d.is_dir()), key=lambda d: -len(d.parts)):
        if not (kept / d.relative_to(saves)).exists() and not any(d.iterdir()):
            d.rmdir()
    shutil.copytree(kept, saves, dirs_exist_ok=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("route")
    ap.add_argument("out", type=Path)
    ap.add_argument("--every", type=float, default=3.0)
    ap.add_argument("--limit", type=float, default=900.0)
    a = ap.parse_args()
    if running():
        sys.exit("The game is already running: nothing started.")
    if a.out.exists():
        sys.exit(f"{a.out} exists already: choose a new folder.")
    if not (BASE / "plugins" / "routes" / f"{a.route}.flight").is_file():
        sys.exit(f"No such route: {a.route}")
    if not os.environ.get("VIbe_GAME_DIR"):
        sys.exit("Set VIbe_GAME_DIR first.")
    saves = next(DATA.glob("*/saves"))
    crash_log = saves.parent / "crashes.log"
    crash_size = crash_log.stat().st_size if crash_log.exists() else 0
    a.out.mkdir(parents=True)
    kept = a.out / "saves-before"
    shutil.copytree(saves, kept)
    reports = set(RESULTS.iterdir()) if RESULTS.exists() else set()

    env = dict(os.environ, VIRAGE_AUTO="1", VIRAGE_EXIT="1", VIRAGE_KEEP_STARTUP="1", VIRAGE_SNAPSHOTS="1",
               VIRAGE_ROUTE=f"routes\\{a.route}.flight", VIRAGE_LABEL=a.route, VIbe_LOG="info", NO_COLOR="1")
    env.setdefault("VIbe_DATA_DIR", str(DATA))
    env.setdefault("VIbe_CACHE_DIR", str(ROAMING / "cache" / "bases" / "vibe-2.0"))
    start, code, shots, last, live = time.time(), None, 0, 0.0, False
    game = subprocess.Popen([str(BASE / "VIbe.exe")], cwd=BASE, env=env)
    try:
        while time.time() - start < a.limit:
            code = game.poll()
            if code is not None:
                break
            if not live and FLIGHT_LOG.exists() and FLIGHT_LOG.stat().st_mtime > start:
                live = "run_01 started" in FLIGHT_LOG.read_text("utf-8", "ignore")
            if live and time.time() - last >= a.every:
                last = time.time()
                hwnd = window_of(game.pid)
                if hwnd and picture(hwnd, a.out / f"frame_{shots + 1:03d}_{int(last - start):03d}s.png"):
                    shots += 1
            time.sleep(0.25)
    finally:
        if game.poll() is None:
            game.terminate()
            game.wait(timeout=30)
        time.sleep(2)
        put_back(kept, saves, a.out / "saves-of-the-run")

    new = [p for p in RESULTS.iterdir() if p not in reports] if RESULTS.exists() else []
    report = next((p / "series_summary.json" for p in new if (p / "series_summary.json").is_file()), None)
    loader = read_loader_log((BASE / "vise.log").read_text("utf-8", "ignore"))
    crashed = crash_log.exists() and crash_log.stat().st_size > crash_size
    bad = verdict(code, loader, crashed, report is not None)
    result = {"route": a.route, "passed": not bad, "problems": bad,
              "frame_times_valid": code == 0, "exit_code": code, "pictures": shots,
              "seconds": round(time.time() - start), "loader": loader, "report": str(report) if report else None}
    (a.out / "result.json").write_text(json.dumps(result, indent=1), "utf-8")
    print(json.dumps(result, indent=1))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

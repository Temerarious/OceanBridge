"""OceanBridge End-User Builder & Progress Window.

Finds both titles on the user's PC, validates disk space and file integrity,
runs the conversion pipeline to build the island and pause-map add-on locally,
and checks whether an existing installation is already up to date.

No files from either title are distributed with this builder.

Error codes:
  OB-01  Base (newer) title folder missing or not found
  OB-02  Older (predecessor) title folder missing or not found
  OB-03  Unsupported build or missing required loader/archive layout
  OB-04  Insufficient free disk space on the target drive
  OB-05  Damaged or incomplete source/built files
  OB-06  Conversion or installation step failed
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

BUILDER_VERSION = "0.1.5"
MIN_FREE_GB_DEFAULT = 35.0


class BuilderError(RuntimeError):
    """Structured error carrying an OB-01..OB-06 code and user recovery hint."""

    def __init__(self, code: str, title: str, detail: str, hint: str = ""):
        self.code = code
        self.title = title
        self.detail = detail
        self.hint = hint
        super().__init__(f"[{code}] {title}: {detail}")


@dataclass
class BuildConfig:
    base_dir: Optional[Path] = None
    older_dir: Optional[Path] = None
    mod_root: Optional[Path] = None
    work_dir: Optional[Path] = None
    repo_root: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent)
    min_free_gb: float = MIN_FREE_GB_DEFAULT
    dry_run: bool = False
    force: bool = False


@dataclass
class StepSpec:
    step_id: str
    label: str
    weight: float
    fn: Callable[[BuildConfig, Callable[[float, str], None]], None]


def format_eta(seconds: float) -> str:
    if seconds <= 0 or seconds != seconds:
        return "calculating..."
    s = int(round(seconds))
    if s < 60:
        return f"{s}s left"
    m, sec = divmod(s, 60)
    if m < 60:
        return f"{m}m {sec:02d}s left"
    h, m = divmod(m, 60)
    return f"{h}h {m:02d}m left"


def detect_from_vibe_launcher_config() -> tuple[Optional[Path], Optional[Path]]:
    """Reads standard VIbe launcher config if present; returns (base_dir, mod_root)."""
    appdata = os.environ.get("APPDATA")
    if not appdata:
        return None, None
    cfg_path = Path(appdata) / "app.temerarious.vibe" / "launcher-config.json"
    if not cfg_path.is_file():
        return None, None
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception:
        return None, None
    paths = cfg.get("paths") or {}
    base_dir = Path(paths["gameDir"]) if paths.get("gameDir") else None
    app_dir = Path(paths["appDir"]) if paths.get("appDir") else None
    mod_root = None
    if app_dir:
        cand = app_dir / "bases" / "vibe-2.0"
        if cand.is_dir():
            mod_root = cand
    return base_dir, mod_root


def resolve_paths(cfg: BuildConfig) -> BuildConfig:
    """Fills missing paths from environment variables and launcher config."""
    auto_base, auto_mod = detect_from_vibe_launcher_config()
    if cfg.base_dir is None:
        env_base = os.environ.get("OB_BASE_DIR")
        cfg.base_dir = Path(env_base) if env_base else auto_base
    if cfg.older_dir is None:
        env_old = os.environ.get("OB_OLDER_DIR")
        if env_old:
            cfg.older_dir = Path(env_old)
    if cfg.mod_root is None:
        env_mod = os.environ.get("OB_MOD_ROOT")
        cfg.mod_root = Path(env_mod) if env_mod else auto_mod
    if cfg.work_dir is None and cfg.mod_root is not None:
        cfg.work_dir = cfg.mod_root / "oceanbridge_work"
    return cfg


def validate_base_title(base_dir: Optional[Path]) -> str:
    """Validates the newer title directory; returns a short build fingerprint."""
    if base_dir is None or not base_dir.is_dir():
        raise BuilderError(
            "OB-01",
            "Base title folder not found",
            f"Directory does not exist: {base_dir}",
            "Point the builder to your installed copy of the newer title (--base-dir).",
        )
    masters = list(base_dir.glob("game_*_master.exe"))
    if not masters:
        raise BuilderError(
            "OB-01",
            "Base title executable missing",
            f"No game_*_master.exe found in {base_dir}",
            "Select the folder containing the newer title's main executable and archives.",
        )
    master = masters[0]
    size = master.stat().st_size
    if size < 1024:
        raise BuilderError(
            "OB-05",
            "Damaged base title executable",
            f"{master.name} appears truncated ({size} bytes).",
            "Verify your installation of the newer title before running the builder.",
        )
    # Check expected archive layout (OB-03)
    if not (base_dir / "data").is_dir() and not list(base_dir.glob("*.rpf")):
        raise BuilderError(
            "OB-03",
            "Unsupported base title layout",
            f"Expected data/ or archive files in {base_dir}.",
            "Ensure you are using a supported PC build of the newer title.",
        )
    h = hashlib.sha256(f"{master.name}:{size}".encode("utf-8")).hexdigest()[:16]
    return h


def validate_older_title(older_dir: Optional[Path]) -> str:
    """Validates the predecessor title directory; returns a short build fingerprint."""
    if older_dir is None or not older_dir.is_dir():
        raise BuilderError(
            "OB-02",
            "Older title folder not found",
            f"Directory does not exist: {older_dir}",
            "Point the builder to your installed copy of the predecessor title (--older-dir).",
        )
    required = ["x64a.rpf", "common.rpf"]
    missing = [name for name in required if not (older_dir / name).is_file()]
    if missing:
        raise BuilderError(
            "OB-02",
            "Older title archives missing",
            f"Missing {', '.join(missing)} in {older_dir}",
            "Select the root installation directory of the predecessor title.",
        )
    for name in required:
        if (older_dir / name).stat().st_size < 1024:
            raise BuilderError(
                "OB-05",
                "Damaged older title archive",
                f"{name} in {older_dir} appears empty or truncated.",
                "Verify your predecessor title installation and retry.",
            )
    sig = "|".join(f"{n}:{(older_dir / n).stat().st_size}" for n in required)
    return hashlib.sha256(sig.encode("utf-8")).hexdigest()[:16]


def check_disk_space(target_dir: Path, min_free_gb: float) -> float:
    """Checks free disk space in GB on target_dir's volume; raises OB-04 if too low."""
    probe = target_dir
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    usage = shutil.disk_usage(probe)
    free_gb = usage.free / (1024.0 ** 3)
    if free_gb < min_free_gb:
        raise BuilderError(
            "OB-04",
            "Not enough free disk space",
            f"Only {free_gb:.1f} GB free on {probe}; at least {min_free_gb:.1f} GB required.",
            "Free up disk space or choose another drive with --work-dir.",
        )
    return free_gb


def check_late_replacements_warning(mod_root: Optional[Path]) -> Optional[str]:
    """Checks vise.log for late_replacements > 0 after a cold shader build."""
    if not mod_root:
        return None
    log_path = mod_root / "vise.log"
    if not log_path.is_file():
        return None
    try:
        text = log_path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return None
    for line in reversed(text.splitlines()[-200:]):
        if "late_replacements=" in line:
            part = line.split("late_replacements=", 1)[1].split()[0]
            try:
                if int(part) > 0:
                    return (
                        f"Previous launch reported late_replacements={part} (usually caused by "
                        "first-run shader preparation exceeding the 10-minute mount watch limit). "
                        "Restart the title once after shader preparation finishes so all mount "
                        "replacements load cleanly (late_replacements=0)."
                    )
            except ValueError:
                pass
            break
    return None


def plugin_dir(mod_root: Path) -> Path:
    plugins = mod_root / "plugins"
    if plugins.is_dir():
        for entry in plugins.iterdir():
            if entry.is_dir():
                name = entry.name.lower()
                if name in ("ocean-bridge", "oceanbridge") or name.endswith("-ocean-bridge"):
                    return entry
    return plugins / "ocean-bridge"


def manifest_path(mod_root: Path) -> Path:
    return plugin_dir(mod_root) / "oceanbridge_manifest.json"


def is_install_up_to_date(mod_root: Path, base_fp: str, older_fp: str) -> bool:
    """Returns True if an existing OceanBridge install matches current builder & titles."""
    mp = manifest_path(mod_root)
    if not mp.is_file():
        return False
    try:
        data = json.loads(mp.read_text(encoding="utf-8"))
    except Exception:
        return False
    if (data.get("builder_version") != BUILDER_VERSION or
            data.get("base_fingerprint") != base_fp or
            data.get("older_fingerprint") != older_fp):
        return False
    # Verify core add-on, base-map override, vegetation, and inland water outputs exist
    required_dirs = [
        mod_root / "mods" / "stream" / "lsopening",
        mod_root / "mods" / "stream" / "lsmap",
        mod_root / "mods" / "stream" / "addon" / "lsbridge",
        mod_root / "mods" / "stream" / "addon" / "lsland",
        mod_root / "mods" / "stream" / "addon" / "lsrest",
        mod_root / "mods" / "stream" / "addon" / "lsmap",
        mod_root / "mods" / "stream" / "addon" / "lsplants",
        plugin_dir(mod_root) / "addons",
        plugin_dir(mod_root) / "addons" / "plants",
    ]
    water_zmt = mod_root / "mods" / "platform" / "levels" / "americas" / "water.zmt"
    return water_zmt.is_file() and all(d.is_dir() and any(d.iterdir()) for d in required_dirs)


def write_manifest(mod_root: Path, base_fp: str, older_fp: str) -> Path:
    mp = manifest_path(mod_root)
    mp.parent.mkdir(parents=True, exist_ok=True)
    built_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    payload = {
        "schema": "oceanbridge-manifest-v1",
        "status": "ready",
        "version": BUILDER_VERSION,
        "builder_version": BUILDER_VERSION,
        "base_fingerprint": base_fp,
        "older_fingerprint": older_fp,
        "components": [
            "base_access",
            "bridge",
            "island",
            "countryside_smooth",
            "textures",
            "vegetation",
            "inland_water",
            "minimap",
        ],
        "built_at": built_at,
        "built_at_utc": built_at,
    }
    mp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return mp


def _step_env(cfg: BuildConfig) -> dict[str, str]:
    env = dict(os.environ)
    if cfg.base_dir is not None:
        env["OB_BASE_DIR"] = str(cfg.base_dir)
    if cfg.older_dir is not None:
        env["OB_OLDER_DIR"] = str(cfg.older_dir)
    if cfg.mod_root is not None:
        env["OB_MOD_ROOT"] = str(cfg.mod_root)
    if cfg.work_dir is not None:
        env["OB_WORK_DIR"] = str(cfg.work_dir)
    if not env.get("OB_REF"):
        for cand in (cfg.repo_root, cfg.repo_root / "third_party"):
            if (cand / "ref").is_dir():
                env["OB_REF"] = str(cand)
                break
    return env


def run_tool_step(
    cmd: list[str],
    cwd: Path,
    step_label: str,
    dry_run: bool,
    report: Callable[[float, str], None],
    env: Optional[dict[str, str]] = None,
) -> None:
    report(0.1, f"Starting: {step_label}")
    if dry_run:
        report(1.0, f"[dry-run] Would run: {' '.join(cmd)}")
        return
    proc = subprocess.run(cmd, cwd=str(cwd), env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip()[-400:]
        raise BuilderError(
            "OB-06",
            f"Build step failed: {step_label}",
            f"Command exited with code {proc.returncode}. {tail}",
            "Check the builder log and ensure both titles, OB_REF reference tools, and disk space are intact.",
        )
    report(1.0, f"Finished: {step_label}")


def _copy_dir_contents(src: Path, dst: Path) -> None:
    if not src.is_dir():
        return
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        target = dst / item.name
        if item.is_dir():
            shutil.copytree(item, target, dirs_exist_ok=True)
        else:
            shutil.copy2(item, target)


def build_pipeline_steps() -> list[StepSpec]:
    def step_check_tools(cfg: BuildConfig, report: Callable[[float, str], None]) -> None:
        required_scripts = [
            cfg.repo_root / "tools" / "ls_bridge.py",
            cfg.repo_root / "tools" / "ls_opening.py",
            cfg.repo_root / "tools" / "ls_clear.py",
            cfg.repo_root / "tools" / "ls_export.py",
            cfg.repo_root / "tools" / "ls_heights_all.py",
            cfg.repo_root / "tools" / "ls_land.py",
            cfg.repo_root / "tools" / "ls_land_all.py",
            cfg.repo_root / "tools" / "ls_buildings.py",
            cfg.repo_root / "tools" / "ls_pictures.py",
            cfg.repo_root / "dev" / "island" / "s" / "smooth.py",
            cfg.repo_root / "dev" / "island" / "tiles.py",
            cfg.repo_root / "dev" / "map" / "heights.py",
            cfg.repo_root / "dev" / "map" / "outline.py",
            cfg.repo_root / "dev" / "map" / "roads.py",
            cfg.repo_root / "dev" / "map" / "tiles.py",
            cfg.repo_root / "dev" / "plants_water" / "plantcut.py",
            cfg.repo_root / "dev" / "plants_water" / "place.py",
            cfg.repo_root / "dev" / "plants_water" / "swap_low.py",
            cfg.repo_root / "dev" / "plants_water" / "grass_cover.py",
            cfg.repo_root / "dev" / "plants_water" / "water.py",
            cfg.repo_root / "dev" / "plants_water" / "waterfile.py",
        ]
        missing = [str(p.relative_to(cfg.repo_root)) for p in required_scripts if not p.is_file()]
        if missing:
            raise BuilderError(
                "OB-05",
                "Incomplete builder package",
                f"Missing required generator scripts in {cfg.repo_root}: {', '.join(missing)}",
                "Re-download the complete OceanBridge release package.",
            )
        report(1.0, f"Verified all {len(required_scripts)} map, island, bridge, and minimap generator scripts.")

    def step_export(cfg: BuildConfig, report: Callable[[float, str], None]) -> None:
        py = sys.executable
        env = _step_env(cfg)
        run_tool_step(
            [py, str(cfg.repo_root / "tools" / "ls_export.py"), "--older", str(cfg.older_dir)],
            cfg.repo_root,
            "Export predecessor map geometry & metadata",
            cfg.dry_run,
            lambda f, m: report(f * 0.6, m),
            env=env,
        )
        run_tool_step(
            [py, str(cfg.repo_root / "tools" / "ls_heights_all.py")],
            cfg.repo_root,
            "Generate combined island heightfield data",
            cfg.dry_run,
            lambda f, m: report(0.6 + f * 0.4, m),
            env=env,
        )

    def step_base_access_and_bridge(cfg: BuildConfig, report: Callable[[float, str], None]) -> None:
        assert cfg.work_dir is not None and cfg.mod_root is not None
        py = sys.executable
        env = _step_env(cfg)
        opening_out = cfg.mod_root / "mods" / "stream" / "lsopening"
        run_tool_step(
            [py, str(cfg.repo_root / "tools" / "ls_opening.py"), str(cfg.work_dir), "write"],
            cfg.repo_root,
            "Patch local base-map deck & collision openings for bridge access",
            cfg.dry_run,
            lambda f, m: report(f * 0.35, m),
            env=env,
        )
        run_tool_step(
            [py, str(cfg.repo_root / "tools" / "ls_clear.py"), str(cfg.work_dir / "zm" / "map"), str(opening_out)],
            cfg.repo_root,
            "Clear obstructing freeway props at bridge ramp mouth",
            cfg.dry_run,
            lambda f, m: report(0.35 + f * 0.25, m),
            env=env,
        )
        run_tool_step(
            [py, str(cfg.repo_root / "tools" / "ls_bridge.py"), "build", str(cfg.work_dir)],
            cfg.repo_root,
            "Build ocean highway bridge deck, ramps, and piers",
            cfg.dry_run,
            lambda f, m: report(0.60 + f * 0.40, m),
            env=env,
        )
        if not cfg.dry_run:
            _copy_dir_contents(cfg.work_dir / "opening", opening_out)

    def step_land(cfg: BuildConfig, report: Callable[[float, str], None]) -> None:
        py = sys.executable
        env = _step_env(cfg)
        run_tool_step(
            [py, str(cfg.repo_root / "tools" / "ls_land_all.py")],
            cfg.repo_root,
            "Build island terrain & collision tiles",
            cfg.dry_run,
            report,
            env=env,
        )

    def step_island_and_smooth(cfg: BuildConfig, report: Callable[[float, str], None]) -> None:
        assert cfg.work_dir is not None
        py = sys.executable
        env = _step_env(cfg)
        run_tool_step(
            [py, str(cfg.repo_root / "tools" / "ls_buildings.py"), "--grouped"],
            cfg.repo_root,
            "Build updated island roads, towns, city, and interiors",
            cfg.dry_run,
            lambda f, m: report(f * 0.65, m),
            env=env,
        )
        run_tool_step(
            [py, str(cfg.repo_root / "dev" / "island" / "tiles.py"), str(cfg.work_dir / "island")],
            cfg.repo_root,
            "Apply countryside terrain smoothing & finalize island tiles",
            cfg.dry_run,
            lambda f, m: report(0.65 + f * 0.35, m),
            env=env,
        )

    def step_textures(cfg: BuildConfig, report: Callable[[float, str], None]) -> None:
        py = sys.executable
        env = _step_env(cfg)
        run_tool_step(
            [py, str(cfg.repo_root / "tools" / "ls_pictures.py")],
            cfg.repo_root,
            "Build local island & bridge texture packs",
            cfg.dry_run,
            report,
            env=env,
        )

    def step_inland_water(cfg: BuildConfig, report: Callable[[float, str], None]) -> None:
        assert cfg.work_dir is not None and cfg.mod_root is not None
        py = sys.executable
        env = _step_env(cfg)
        run_tool_step(
            [py, str(cfg.repo_root / "dev" / "plants_water" / "water.py")],
            cfg.repo_root,
            "Build inland lakes, reservoirs, and river quads above sea level",
            cfg.dry_run,
            lambda f, m: report(f * 0.55, m),
            env=env,
        )
        run_tool_step(
            [py, str(cfg.repo_root / "dev" / "plants_water" / "waterfile.py")],
            cfg.repo_root,
            "Pack local water.zmt override (with sea cut out under island)",
            cfg.dry_run,
            lambda f, m: report(0.55 + f * 0.45, m),
            env=env,
        )
        if not cfg.dry_run:
            src_zmt = cfg.work_dir / "out" / "water" / "B_sea_cut" / "water.zmt"
            dst_zmt = cfg.mod_root / "mods" / "platform" / "levels" / "americas" / "water.zmt"
            if src_zmt.is_file():
                dst_zmt.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_zmt, dst_zmt)

    def step_vegetation(cfg: BuildConfig, report: Callable[[float, str], None]) -> None:
        assert cfg.work_dir is not None and cfg.mod_root is not None
        py = sys.executable
        env = _step_env(cfg)
        plants_stream = cfg.mod_root / "mods" / "stream" / "addon" / "lsplants"
        plants_out = cfg.work_dir / "out" / "island"
        run_tool_step(
            [py, str(cfg.repo_root / "dev" / "plants_water" / "plantcut.py"), str(plants_stream)],
            cfg.repo_root,
            "Rebuild low-foliage cut-out drawables",
            cfg.dry_run,
            lambda f, m: report(f * 0.35, m),
            env=env,
        )
        run_tool_step(
            [py, str(cfg.repo_root / "dev" / "plants_water" / "place.py"), str(plants_out), "-15000", "5000", "-6000", "17000"],
            cfg.repo_root,
            "Generate 254 m distance-streamed island vegetation tiles",
            cfg.dry_run,
            lambda f, m: report(0.35 + f * 0.45, m),
            env=env,
        )
        if not cfg.dry_run:
            dst_tiles = plugin_dir(cfg.mod_root) / "addons" / "plants"
            dst_street = plugin_dir(cfg.mod_root) / "addons" / "plants_street"
            dst_grass = plugin_dir(cfg.mod_root) / "addons" / "plants_grass"
            _copy_dir_contents(plants_out / "main", dst_tiles)
            _copy_dir_contents(plants_out / "street", dst_street)
            tile_files = sorted(str(p) for p in dst_tiles.glob("*.json"))
            for i in range(0, len(tile_files), 150):
                run_tool_step(
                    [py, str(cfg.repo_root / "dev" / "plants_water" / "swap_low.py"), *tile_files[i : i + 150]],
                    cfg.work_dir,
                    "Apply cut-out foliage hashes to vegetation tiles",
                    cfg.dry_run,
                    lambda f, m: report(0.75 + f * 0.12, m),
                    env=env,
                )
            run_tool_step(
                [py, str(cfg.repo_root / "dev" / "plants_water" / "grass_cover.py"), str(dst_grass)],
                cfg.repo_root,
                "Generate biome-matched grass & wildflower cover tiles",
                cfg.dry_run,
                lambda f, m: report(0.87 + f * 0.13, m),
                env=env,
            )
        else:
            report(1.0, "[dry-run] Would swap low-foliage hashes and generate biome grass cover tiles")

    def step_minimap(cfg: BuildConfig, report: Callable[[float, str], None]) -> None:
        assert cfg.work_dir is not None and cfg.mod_root is not None
        py = sys.executable
        env = _step_env(cfg)
        map_out = cfg.work_dir / "map"
        run_tool_step(
            [py, str(cfg.repo_root / "dev" / "map" / "heights.py")],
            cfg.repo_root,
            "Extract predecessor heightmap for pause map & minimap",
            cfg.dry_run,
            lambda f, m: report(f * 0.2, m),
            env=env,
        )
        run_tool_step(
            [py, str(cfg.repo_root / "dev" / "map" / "outline.py")],
            cfg.repo_root,
            "Trace island coastline outline for pause map",
            cfg.dry_run,
            lambda f, m: report(0.2 + f * 0.2, m),
            env=env,
        )
        run_tool_step(
            [py, str(cfg.repo_root / "dev" / "map" / "roads.py")],
            cfg.repo_root,
            "Extract island road network for pause map & minimap",
            cfg.dry_run,
            lambda f, m: report(0.4 + f * 0.2, m),
            env=env,
        )
        run_tool_step(
            [py, str(cfg.repo_root / "dev" / "map" / "tiles.py"), str(map_out), "whole"],
            cfg.repo_root,
            "Render pause map & minimap tiles (new island + bridge crossing)",
            cfg.dry_run,
            lambda f, m: report(0.6 + f * 0.4, m),
            env=env,
        )
        if not cfg.dry_run:
            _copy_dir_contents(map_out / "new", cfg.mod_root / "mods" / "stream" / "addon" / "lsmap")
            _copy_dir_contents(map_out / "replace", cfg.mod_root / "mods" / "stream" / "lsmap")

    def step_verify_install(cfg: BuildConfig, report: Callable[[float, str], None]) -> None:
        assert cfg.mod_root is not None
        report(0.5, "Checking base-map overrides, bridge, island, minimap, and writing manifest...")
        if not cfg.dry_run:
            base_fp = validate_base_title(cfg.base_dir)
            older_fp = validate_older_title(cfg.older_dir)
            write_manifest(cfg.mod_root, base_fp, older_fp)
        warn = check_late_replacements_warning(cfg.mod_root)
        if warn:
            report(1.0, f"NOTE: {warn}")
        else:
            report(1.0, "Installation verified. If shaders rebuild on first start, restart once afterward.")

    return [
        StepSpec("tools", "Verify generator scripts", 4.0, step_check_tools),
        StepSpec("export", "Export predecessor map & heights", 14.0, step_export),
        StepSpec("base_access", "Patch base-map collision & build bridge", 12.0, step_base_access_and_bridge),
        StepSpec("land", "Build island terrain", 15.0, step_land),
        StepSpec("island", "Build updated island & smooth terrain", 20.0, step_island_and_smooth),
        StepSpec("textures", "Build local texture packs", 9.0, step_textures),
        StepSpec("inland_water", "Build inland lakes & rivers", 7.0, step_inland_water),
        StepSpec("vegetation", "Build distance-streamed vegetation tiles", 9.0, step_vegetation),
        StepSpec("minimap", "Build pause map & minimap", 7.0, step_minimap),
        StepSpec("verify", "Finalize & verify installation", 3.0, step_verify_install),
    ]


def run_builder(
    cfg: BuildConfig,
    on_progress: Optional[Callable[[float, str, str], None]] = None,
) -> dict:
    """Runs validation + build steps, returning a summary dict. Raises BuilderError on failure."""
    def emit(pct: float, step_text: str, eta_text: str) -> None:
        if on_progress:
            on_progress(max(0.0, min(100.0, pct)), step_text, eta_text)

    cfg = resolve_paths(cfg)
    emit(1.0, "Validating base title installation...", "calculating...")
    base_fp = validate_base_title(cfg.base_dir)

    emit(3.0, "Validating older title installation...", "calculating...")
    older_fp = validate_older_title(cfg.older_dir)

    if cfg.mod_root is None:
        raise BuilderError(
            "OB-03",
            "Mod loader folder not found",
            "Could not locate a VISE or ViceHook mod root directory.",
            "Specify the mod loader folder with --mod-root.",
        )

    if not cfg.force and is_install_up_to_date(cfg.mod_root, base_fp, older_fp):
        warn = check_late_replacements_warning(cfg.mod_root)
        emit(100.0, "OceanBridge is already up to date.", "done")
        return {
            "status": "up_to_date",
            "base_fingerprint": base_fp,
            "older_fingerprint": older_fp,
            "warning": warn,
        }

    free_gb = check_disk_space(cfg.work_dir or cfg.mod_root, cfg.min_free_gb)
    emit(5.0, f"Disk space OK ({free_gb:.1f} GB free). Starting build...", "calculating...")

    steps = build_pipeline_steps()
    total_weight = sum(s.weight for s in steps)
    done_weight = 0.0
    t_start = time.monotonic()

    for idx, step in enumerate(steps, 1):
        def report_sub(frac: float, msg: str) -> None:
            cur_w = done_weight + step.weight * max(0.0, min(1.0, frac))
            pct = 5.0 + 95.0 * (cur_w / total_weight)
            elapsed = time.monotonic() - t_start
            eta = (elapsed * (100.0 - pct) / max(pct - 5.0, 0.5)) if pct > 6.0 else 0.0
            emit(pct, f"Step {idx}/{len(steps)}: {msg}", format_eta(eta))

        step.fn(cfg, report_sub)
        done_weight += step.weight

    emit(100.0, "OceanBridge build complete.", "done")
    return {
        "status": "built" if not cfg.dry_run else "dry_run_ok",
        "base_fingerprint": base_fp,
        "older_fingerprint": older_fp,
        "warning": check_late_replacements_warning(cfg.mod_root),
    }


def launch_gui(cfg: BuildConfig) -> int:
    """Opens a standalone native Windows UI (independent of any launcher folder)."""
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    cfg = resolve_paths(cfg)
    root = tk.Tk()
    root.title(f"OceanBridge Builder v{BUILDER_VERSION}")
    root.geometry("620x420")
    root.resizable(False, False)

    frame = ttk.Frame(root, padding=16)
    frame.pack(fill=tk.BOTH, expand=True)

    ttk.Label(frame, text="OceanBridge — Standalone Map Builder", font=("Segoe UI", 12, "bold")).pack(anchor=tk.W)
    ttk.Label(
        frame,
        text="Works independently of any launcher. Choose your local folders or let auto-detect fill them.",
    ).pack(anchor=tk.W, pady=(2, 10))

    base_var = tk.StringVar(value=str(cfg.base_dir) if cfg.base_dir else "")
    older_var = tk.StringVar(value=str(cfg.older_dir) if cfg.older_dir else "")
    mod_var = tk.StringVar(value=str(cfg.mod_root) if cfg.mod_root else "")

    def add_picker(label: str, var: tk.StringVar) -> None:
        row = ttk.Frame(frame)
        row.pack(fill=tk.X, pady=3)
        ttk.Label(row, text=label, width=16).pack(side=tk.LEFT)
        ttk.Entry(row, textvariable=var).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))
        def _browse() -> None:
            chosen = filedialog.askdirectory(title=f"Select {label}")
            if chosen:
                var.set(chosen)
        ttk.Button(row, text="Browse...", command=_browse, width=10).pack(side=tk.RIGHT)

    add_picker("Newer title:", base_var)
    add_picker("Older title:", older_var)
    add_picker("Mod root:", mod_var)

    step_var = tk.StringVar(value="Ready. Click Start Build to validate and build locally.")
    eta_var = tk.StringVar(value="0%  •  idle")
    ttk.Label(frame, textvariable=step_var, wraplength=580).pack(anchor=tk.W, pady=(12, 4))

    bar = ttk.Progressbar(frame, orient=tk.HORIZONTAL, length=580, mode="determinate", maximum=100.0)
    bar.pack(fill=tk.X, pady=4)
    ttk.Label(frame, textvariable=eta_var).pack(anchor=tk.W, pady=(2, 8))

    log_box = tk.Text(frame, height=7, state=tk.DISABLED, font=("Consolas", 9))
    log_box.pack(fill=tk.BOTH, expand=True)

    btn_row = ttk.Frame(frame)
    btn_row.pack(fill=tk.X, pady=(10, 0))
    start_btn = ttk.Button(btn_row, text="Start Build")
    start_btn.pack(side=tk.RIGHT)

    result_code = [0]

    def append_log(line: str) -> None:
        log_box.configure(state=tk.NORMAL)
        log_box.insert(tk.END, line + "\n")
        log_box.see(tk.END)
        log_box.configure(state=tk.DISABLED)

    def on_progress(pct: float, text: str, eta: str) -> None:
        def _upd() -> None:
            bar["value"] = pct
            step_var.set(text)
            eta_var.set(f"{pct:.0f}%  •  {eta}")
            append_log(f"[{pct:3.0f}%] {text}")
        root.after(0, _upd)

    def start_build() -> None:
        start_btn.configure(state=tk.DISABLED)
        run_cfg = BuildConfig(
            base_dir=Path(base_var.get().strip()) if base_var.get().strip() else None,
            older_dir=Path(older_var.get().strip()) if older_var.get().strip() else None,
            mod_root=Path(mod_var.get().strip()) if mod_var.get().strip() else None,
            work_dir=cfg.work_dir,
            repo_root=cfg.repo_root,
            min_free_gb=cfg.min_free_gb,
            dry_run=cfg.dry_run,
            force=cfg.force,
        )

        def worker() -> None:
            try:
                res = run_builder(run_cfg, on_progress=on_progress)
                if res.get("warning"):
                    root.after(0, lambda: messagebox.showwarning("OceanBridge — First-Launch Note", res["warning"]))
                root.after(0, lambda: (append_log(f"Finished: {res['status']}"), start_btn.configure(state=tk.NORMAL)))
            except BuilderError as exc:
                result_code[0] = 1
                msg = f"{exc}\n\n{exc.hint}".strip()
                root.after(0, lambda: (
                    append_log(msg),
                    messagebox.showerror(f"OceanBridge Error ({exc.code})", msg),
                    start_btn.configure(state=tk.NORMAL),
                ))
            except Exception as exc:
                result_code[0] = 1
                root.after(0, lambda: (
                    append_log(str(exc)),
                    messagebox.showerror("OceanBridge Error (OB-06)", str(exc)),
                    start_btn.configure(state=tk.NORMAL),
                ))

        threading.Thread(target=worker, daemon=True).start()

    start_btn.configure(command=start_build)
    root.mainloop()
    return result_code[0]


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="OceanBridge End-User Builder (OB-01..OB-06)")
    ap.add_argument("--base-dir", type=Path, help="Path to the newer title installation")
    ap.add_argument("--older-dir", type=Path, help="Path to the older (predecessor) title installation")
    ap.add_argument("--mod-root", type=Path, help="Path to the VISE or ViceHook mod root folder")
    ap.add_argument("--work-dir", type=Path, help="Temporary build workspace folder")
    ap.add_argument("--min-free-gb", type=float, default=MIN_FREE_GB_DEFAULT)
    ap.add_argument("--dry-run", action="store_true", help="Validate everything and simulate steps without modifying files")
    ap.add_argument("--force", action="store_true", help="Rebuild even if already up to date")
    ap.add_argument("--cli", action="store_true", help="Run in headless console mode without a progress window")
    args = ap.parse_args(argv)

    cfg = BuildConfig(
        base_dir=args.base_dir,
        older_dir=args.older_dir,
        mod_root=args.mod_root,
        work_dir=args.work_dir,
        min_free_gb=args.min_free_gb,
        dry_run=args.dry_run,
        force=args.force,
    )
    if args.cli:
        try:
            res = run_builder(cfg, on_progress=lambda p, t, e: print(f"[{p:5.1f}%] ({e}) {t}", flush=True))
            print("RESULT:", json.dumps(res))
            return 0
        except BuilderError as exc:
            print(f"ERROR [{exc.code}] {exc.title}: {exc.detail}", file=sys.stderr)
            if exc.hint:
                print(f"HINT: {exc.hint}", file=sys.stderr)
            return 1
    return launch_gui(cfg)


if __name__ == "__main__":
    raise SystemExit(main())

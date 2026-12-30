<p align="center">
  <img src="logo.png" alt="OceanBridge logo" width="320">
</p>

# OceanBridge

OceanBridge brings the entirety of this game's predecessor map into the game, across a custom-built ocean bridge over the western waters. The original map stays where it is and stays playable.

> **Work in progress.** The map and bridge are working, and the standalone end-user builder (`builder/oceanbridge_builder.py`) now includes preflight checks (`OB-01`..`OB-06`), up-to-date manifest tracking, and a native progress window. It does not depend on any launcher folder and defaults to its own window when run standalone.

## How it will work

1. You need your own copy of both games. No files from either game are in this repository or in any release.
2. On first use, the builder finds both games, converts the older map on your PC and installs it as an add-on. A progress window shows the step, the percentage and the time left.
3. Later starts only check that the map is up to date.

The mod adds files next to the game. It does not change the game's own files.

It needs a mod loader (VISE or ViceHook).

## State of the map

| Part | State |
|---|---|
| Ocean bridge, drivable from end to end | Working |
| Land, roads, towns and city | Working; major countryside rough spots smoothed and verified |
| Pause map and minimap | Land, water, roads and buildings are drawn on the development PC. No GPS routes, street or area names, or icons on the new island yet. The builder does not make the map files yet |
| A first set of shop interiors | Working |
| Other interiors | Not done |
| Trees, plants and grass | Working; 861 distance-streamed 254 m vegetation tiles (~225k plants) verified in-game |
| Lakes and rivers above sea level | Working; inland lakes, reservoirs, and rivers (`water.zmt`) verified in-game |
| Builder and progress window | Standalone GUI + CLI (`builder/oceanbridge_builder.py`) with `OB-01`..`OB-06` checks and manifest tracking |

## What is here

- `builder` – standalone end-user builder (`oceanbridge_builder.py`) with native progress window, folder pickers, `OB-01`..`OB-06` preflight checks, and manifest tracking; runs independently of any launcher
- `src` – the mod: map loading, bridge, map borders, properties
- `src_map` – the plugin for the pause map and minimap, with its settings file `ls_map.ini`
- `src_textures` – loads the picture packs made on your PC
- `tools` – conversion scripts, as used in development. They are not yet one program; some need `OB_REF` set to a folder with the reference tools.
- `dev` – the scripts that built the land outside the city and drew the pause map and minimap, for reference
- `third_party` – code by others, with their licences

## Building the mod

With Visual Studio 2022 and CMake:

```
cmake -S . -B build -A x64
cmake --build build --config Release
```

This does not build the pause map plugin. For that, run `src_map\build.cmd` from a Visual Studio x64 developer prompt. It makes `build\out\ls_map.asi`; put `src_map\ls_map.ini` in the same folder as that file.

## Licence and credits

Published under the GPL-3.0; see `LICENSE`.

- AtlasVI Loader (GPL-3.0), changed for this project. The changes are listed in `third_party/atlasvi-loader/CHANGES.md`.
- VISE headers (MIT), see `third_party/vise/LICENSE.txt`.

This is a fan project. It is not affiliated with or endorsed by the makers of either game. Do not share map files built from your copies.

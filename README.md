# OceanBridge

OceanBridge brings the entirety of this game's predecessor map into the game, across a custom-built ocean bridge over the western waters. The original map stays where it is and stays playable.

> **Work in progress.** The builder that lets anyone install this map is not finished. This repository holds the mod's source code and the conversion tools. There is nothing to install yet.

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
| Land, roads, towns and city | Working; some rough spots remain in the ground outside the city |
| Pause map and minimap | Working |
| A first set of shop interiors | Working |
| Other interiors | Not done |
| Trees, plants and grass | Early tests |
| Lakes and rivers above sea level | Not done |
| Builder and progress window | Not done |

## What is here

- `src` – the mod: map loading, bridge, map borders, properties
- `src_map` – pause map and minimap
- `src_textures` – loads the picture packs made on your PC
- `tools` – conversion scripts, as used in development. They are not yet one program; some need `OB_REF` set to a folder with the reference tools.
- `dev` – the scripts that built the land outside the city, for reference
- `third_party` – code by others, with their licences

## Building the mod

With Visual Studio 2022 and CMake:

```
cmake -S . -B build -A x64
cmake --build build --config Release
```

## Licence and credits

Published under the GPL-3.0; see `LICENSE`.

- AtlasVI Loader (GPL-3.0), changed for this project. The changes are listed in `third_party/atlasvi-loader/CHANGES.md`.
- VISE headers (MIT), see `third_party/vise/LICENSE.txt`.

This is a fan project. It is not affiliated with or endorsed by the makers of either game. Do not share map files built from your copies.

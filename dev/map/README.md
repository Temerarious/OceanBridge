# Pause map and minimap

The scripts that drew the older map's squares for the pause map and the minimap, as they were used. Like the rest of `dev`, they are for reference and do not run on another PC as they are.

| Script | What it makes |
|---|---|
| `heights.py` | `g5hm.npz`, the terrain heights, from the older game's `heightmap.dat` |
| `outline.py` | `g5strips.json`, the outline of the land, from those heights |
| `roads.py` | `g5paths.pkl`, the road network, from the older game's `paths.ipl` |
| `tiles.py <out> whole` | the map squares: land, water, roads and buildings |

`tiles.py` also needs:

- `land_all.npz` from `tools/ls_heights_all.py`, `match_own.json` from `tools/ls_own.py`, `route.npz` from `tools/ls_bridge.py`, and the model cells left by the conversion
- the base game's own map squares: a few as moulds (`src`), the ones the bridge crosses (`leo_br`), and a list of their names (`ls2.txt`)
- the map part of the AtlasVI builder (`mapart`, `formats`), which is not included here

It writes two folders. `new` goes to `mods/stream/addon/lsmap`. `replace` goes to `mods/stream/lsmap` and holds changed versions of squares the base game already has. No game file is edited.

The game must also be told to show more rows. The plugin in `src_map` does that. Its settings file `ls_map.ini` must lie beside `ls_map.asi`; without it the plugin does nothing.

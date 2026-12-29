AtlasVI Loader 1.0.4 (GPL-3), changed for the Los Santos add-on, 2026-12-28:
- a `V` line may name a 3D file the game has never had: it gets exactly the pictures on its line (the original needs a copy of the file in one of the game's packs)
- such a file is left alone while no open pack can stand in for it
- a line of the list may be 8,191 characters long (was 255)
- the game's stores are made bigger while it starts (plugin/room.inl, from AtlasVI's editor), and their use is written to the log

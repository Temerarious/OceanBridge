# Development scripts

The scripts that built the land outside the city, as they were used. They are here for reference and as the base for the builder: they do not run on another PC as they are.

- Names such as `@WORK@`, `@TOOLS@`, `@REF@`, `@GAME@`, `@GAME_MODS@` and `@BACKUPS@` stand for folders of the original PC.
- They expect data made from your own copies of both games by earlier steps. That data is not part of this repository.
- Order: `all.sh`, which calls `ground.sh` and `fix.sh`; then `s/smooth.py`; then `write.sh`, `tiles.py` and `swap.sh`.
- `regroup.py` moves models without collision into files that have their own table in the game. Without it the game runs out of places for single models and leaves out the last ones.

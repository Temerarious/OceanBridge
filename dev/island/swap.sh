# puts both towns and the desert into the mod; the old pieces and lists go to $LS_UNDO; $LS_MOD is the name of the picture folder in mods
set -e; G=@BASE@; T=$G/scratch/gta6-ocean-bridge/tools; PY=$T/python312/python.exe; RUN=@GAME_MODS@
if tasklist | grep -qi "^vibe\.exe"; then echo GAME RUNNING; exit 1; fi
[ ! -e $LS_UNDO ]
[ -n "$NOPACKS" ] || for i in 0 1 2 3; do cp $LS_PACKS/ttdb_props_${i}_3.ttpf $RUN/plugins/ls_textures/new_$i.part; done
if [ -z "$NOPACKS" ]; then P=""; for i in 0 1 2 3; do cmp $LS_PACKS/ttdb_props_${i}_3.ttpf $RUN/plugins/ls_textures/new_$i.part & P="$P $!"; done; for p in $P; do wait $p; done; fi
$PY isle/install.py apply; cp $RUN/mods/${LS_MOD:?}/pictures.txt $LS_UNDO/
[ -n "$NOPACKS" ] || for i in 0 1 2 3; do mv -f $RUN/plugins/ls_textures/new_$i.part $RUN/plugins/ls_textures/ttdb_props_${i}_3.ttpf; done
$PY $T/ls_pictures.py $G/ref-tools/ref/VISE/scripts $RUN/mods/stream/addon area/pictures.txt
echo "G -14600 -11500 6500 17400" >> area/pictures.txt; cp area/pictures.txt $RUN/mods/${LS_MOD:?}/
$PY $T/ls_low.py $RUN/plugins/gta6-ocean-bridge/addons $RUN/mods/stream/addon; echo INSTALLED

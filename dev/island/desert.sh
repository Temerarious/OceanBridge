# the finished desert's own blocks: only the bank rule and the line sheets -> isle/desert
set -e; cd @WORK@; T=@TOOLS@; PY=$T/python312/python.exe; O=isle/desert2
rm -rf $O; mkdir -p $O/tmp; cp -r gnd/out4/tmp/cells gnd/out4/tmp/solid gnd/out4/tmp/paint.npz $O/tmp/; $PY isle/bank3.py $O gnd/match_roads.json isle/hashnames.json 13295,13296,13297,13298
$PY isle/smooth_d.py $O gnd/match_roads.json isle/hashnames.json 13295,13296,13297,13298
$PY - <<'P'
import sys,glob,os; sys.path.insert(0,'isle/s'); import boxes
for f in glob.glob('isle/desert2/tmp/cells/*')+glob.glob('isle/desert2/tmp/solid/*'):
    if tuple(map(int,os.path.basename(f).split('__')[0].split('_'))) not in boxes.INNER: os.remove(f)
P
$PY lines/relabel.py $O/tmp/cells gnd/lines_map.json; bash lines/build_desert.sh $O --step write --jobs 3 --box -10874 11434 -8314 12970 | grep "near and\|rror"
for i in 0 1; do (PART=$i/2 $PY $T/ls_surfaces.py city $O/stream $O/11_ls_rest.json rest/solidin write) & done; wait; $PY area/boxnew.py $O/stream; rm -rf $O/tmp; echo DESERTDONE

# checks and repairs on the finished blocks, then banks and line sheets
set -e; cd @WORK@; PY=@TOOLS@/python312/python.exe; A=isle/all; S=isle/s; s(){ echo "== $1 $(date +%T)"; }
s ghosts; $PY isle/holes.py kept | head -2; $PY $S/ghost4.py > isle/ghost.txt; head -1 isle/ghost.txt; $PY $S/dropghost.py; s holes; $PY isle/holes.py kept | head -2; $PY isle/holes.py zn | head -2; s underpaint; $PY $S/underpaint.py $A/out4 write | cut -c1-300
s unback; $PY area/s/unback.py $A/out4/tmp/cells $A/land_test2.npz isle/match.json isle/hashnames.json write; s banks; $PY $S/bank.py $A/out4 isle/match.json isle/hashnames.json 13977,13978,13979,13980
s lines; $PY lines/relabel.py $A/out4/tmp/cells area/lines_map.json; s FIXDONE

# the island's ground: land, paint, tracks, leftovers -> isle/all/out4
set -e; cd @WORK@; PY=@TOOLS@/python312/python.exe; A=isle/all; S=isle/s; export GND_NEWK=isle/newk.npy GND_EARTH=$A/earth.npy; mkdir -p $A/out4/tmp
s(){ echo "== $1 $(date +%T)"; }
s land; $PY $S/open_ground.py -14458 5290 -6522 16810 $A/pre2/tmp $A/out4/tmp rest/land_all.npz rest/land_yield2.npz isle/match.json $A/land_test.npz
s press; $PY $S/press.py $A/out4; s recolour; $PY $S/recolour.py $A/out4; s lift; $PY $S/lift.py $A/out4; cp $A/outp/tmp/cells/*.npz $A/out4/tmp/cells/; $PY isle/keep.py $A/out4/tmp; s GROUNDDONE

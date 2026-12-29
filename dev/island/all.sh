set -e; cd @WORK@; R=@REF@; T=@TOOLS@; PY=$T/python312/python.exe; A=isle/all
sc(){ $PY $T/ls_buildings.py --work $1 --land rest/land_all.npz --tris $2 --stock . --donor-dir $T/donors_ls6 --donor-typ "$R/survey/gtav/vespucci/pilot_vb01/donor/am_electronics.#typ" --vise-scripts $R/ref/VISE/scripts --atlas atlas/builder --mould atlas/mould_street --landtmp isle/landtmp2 --out $3 --tmp $3/tmp --match isle/match.json --near lse --skyline lsh --types ls_rest.ztyp --list 11_ls_rest.json --grouped --step scatter --jobs $4; }
rm -rf $A/out4/tmp $A/pre2/tmp isle/raw/tmp; mkdir -p isle/raw/tmp $A/pre2/tmp $A/out4/tmp; echo "cut $(date +%T)"; sc rest/work gnd/empty isle/raw 7; $PY isle/keep.py isle/raw/tmp
echo "shells $(date +%T)"; $PY gnd/pre.py isle/raw/tmp $A/pre/tmp; rm -rf isle/raw/tmp/cells; sc isle/w2 gnd/empty $A/outp 7
echo "roads $(date +%T)"; $PY isle/s/roads.py $A/pre/tmp $A/outp/tmp $A/pre2/tmp | cut -c1-400; [ "$(ls $A/pre2/tmp/cells | wc -l)" = 769 ]; [ "$(ls $A/pre2/tmp/solid | wc -l)" -gt 1400 ]; rm -rf $A/pre/tmp/cells
bash isle/ground.sh; bash isle/fix.sh; echo ALLDONE

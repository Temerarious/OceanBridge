cd @WORK@; R=@REF@; T=@TOOLS@
O=$1; shift; mkdir -p $O/tmp
LS_TRIS=${LS_TRIS:-90000} $T/python312/python.exe $T/ls_buildings.py --work rest/work --land rest/land_all.npz --tris rest/solidin --stock . --donor-dir $T/donors_ls6 --donor-typ "$R/survey/gtav/vespucci/pilot_vb01/donor/am_electronics.#typ" --vise-scripts $R/ref/VISE/scripts --atlas atlas/builder --mould atlas/mould_street --landtmp isle/landtmp --out $O --tmp $O/tmp --match isle/match.json --near lse --skyline lsh --types ls_rest.ztyp --list 11_ls_rest.json --grouped "$@"

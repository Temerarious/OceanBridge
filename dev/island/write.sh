# all blocks as models with collision -> isle/all/out4/stream
set -e; cd @WORK@; T=@TOOLS@; PY=$T/python312/python.exe; O=isle/all/out4; rm -rf $O/stream
bash isle/build.sh $O --step write --jobs 8 | grep "near \|rror"; for i in 0 1 2; do (PART=$i/3 $PY $T/ls_surfaces.py city $O/stream $O/11_ls_rest.json rest/solidin write) & done; wait; $PY area/boxnew.py $O/stream; echo WRITEDONE

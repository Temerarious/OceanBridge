import sys,glob,os; sys.path.insert(0,'isle/s'); import boxes; n=0
for f in glob.glob(sys.argv[1]+'/cells/*')+glob.glob(sys.argv[1]+'/solid/*'):
    if tuple(map(int,os.path.basename(f).split('__')[0].split('_'))) not in boxes.ALL: os.remove(f); n+=1
print('files outside the area left out',n)

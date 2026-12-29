import json,numpy as np,collections
D=collections.defaultdict(list)
for f,i in json.load(open('isle/all/ghosts4.json'))['drop']: D[f].append(i)
n=0
for f,i in D.items():
    t=np.load(f); k=np.ones(len(t),bool); k[i]=False; n+=int((~k).sum()); np.save(f,t[k])
print('left out',n,'triangles in',len(D),'files')

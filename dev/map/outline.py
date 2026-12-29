import numpy as np,json
q=np.load('g5hm.npz'); z,mn=q['z'],q['mn']; m=z>5
h,w=m.shape; seen=np.zeros_like(m); best=[]
for s in zip(*np.nonzero(m)):                       # biggest connected land
    if seen[s]: continue
    st=[s]; seen[s]=1; c=[]
    while st:
        y,x=st.pop(); c.append((y,x))
        for a,b in ((y+1,x),(y-1,x),(y,x+1),(y,x-1)):
            if 0<=a<h and 0<=b<w and m[a,b] and not seen[a,b]: seen[a,b]=1; st.append((a,b))
    if len(c)>len(best): best=c
M=np.zeros_like(m); M[tuple(np.array(best).T)]=1
R=[]
for y in range(0,h):                                # strips of land, one rectangle each
    x=np.flatnonzero(np.diff(np.r_[0,M[y].astype(int),0]))
    for a,b in x.reshape(-1,2): R.append([int(mn[0]+50*a),int(mn[1]+50*y),int(mn[0]+50*b),int(mn[1]+50*y+50)])
json.dump(R,open('g5strips.json','w')); print(len(R),len(best)*2500/1e6,'km2')
xs=np.array(R); print(xs.min(0),xs.max(0))

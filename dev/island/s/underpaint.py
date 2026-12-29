"""road paint and stains with no surface under them get one (the paint itself stays): underpaint.py <out folder> [write]"""
import sys,glob,json,os,numpy as np
from concurrent.futures import ProcessPoolExecutor
sys.path[:0]=['isle/s','area/s','gnd']; import open_ground as O
Q=4; BASE=13824
def one(a):
    fs,wr=a; t=json.load(open('isle/match.json'))['table']; n_=len(t); lift=np.array([m.get('cut')=='lift' for m in t]); see=np.array([bool(m.get('cut')) for m in t]); D=[(f,np.load(f)) for f in fs]; p=np.concatenate([d['p'] for _,d in D]).astype(float); k=np.concatenate([d['k'] for _,d in D]).astype(int); src=np.concatenate([np.full(len(d['k']),i) for i,(_,d) in enumerate(D)])
    f=np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]); L=np.linalg.norm(f,axis=1); flat=(np.abs(f[:,2])>.8*L)&(L>1e-6); b=k%30000; up=flat&lift[b]; w=np.flatnonzero(up)
    if not len(w): return 0,0.,0.,{}
    lo=np.floor(p.reshape(-1,3)[:,:2].min(0))-1; m=(np.ceil(np.ptp(p.reshape(-1,3)[:,:2],axis=0))+3).astype(int)*Q
    # every solid flat surface as samples in boxes of a quarter metre and 0.2 m of height
    s=np.flatnonzero(flat&~see[b]&(k<30000)); bx0,bx1=p[w][...,:2].min((0,1))-1,p[w][...,:2].max((0,1))+1; s=s[(p[s][...,:2].max(1)>bx0).all(1)&(p[s][...,:2].min(1)<bx1).all(1)]
    key=lambda q:((np.floor((q[:,0]-lo[0])*Q).astype(np.int64)*m[1]+np.floor((q[:,1]-lo[1])*Q).astype(np.int64))*20000+np.floor((q[:,2]+500)/.1).astype(np.int64)); H=[]
    for c in np.array_split(s,max(1,len(s)//60000)): q,_=O.samples(p[c],.2); H.append(np.unique(key(q)))
    H=np.unique(np.concatenate(H)) if H else np.zeros(0,np.int64)
    q,i=O.samples(p[w],.2); kk=key(q); ok=np.zeros(len(q),bool)
    for dz in (-2,-1,0,1):
        j=np.searchsorted(H,kk+dz).clip(0,max(len(H)-1,0)); ok|=(H[j]==kk+dz) if len(H) else False
    tot=np.bincount(i,minlength=len(w)); got=np.bincount(i,ok,len(w)); bare=got<.6*np.maximum(tot,1); a_=L/2; W=w[bare]; C={int(x):round(float(a_[W][b[W]==x].sum()),1) for x in np.unique(b[W])}
    if wr and len(W):
        for n,(f_,d) in enumerate(D):
            e=np.flatnonzero(src[W]==n)
            if len(e):
                off=int((src<n).sum()); r=W[e]-off; d=dict(d); np.savez(f_,p=np.concatenate([d['p'],d['p'][r]]),n=np.concatenate([d['n'],d['n'][r]]),k=np.concatenate([d['k'],np.full(len(r),BASE,d['k'].dtype)]))
    return len(W),float(a_[W].sum()),float(a_[w].sum()),C
if __name__=='__main__':
    import collections; G=collections.defaultdict(list)
    for f in glob.glob(sys.argv[1]+'/tmp/cells/*__*.npz'): G[os.path.basename(f).split('__')[0]].append(f)
    with ProcessPoolExecutor(6) as ex: R=list(ex.map(one,[(v,len(sys.argv)>2) for v in G.values()]))
    C=collections.Counter()
    for r in R: C.update(r[3])
    t=json.load(open('isle/match.json')); inv={}
    for a,b in t['use'].items(): inv.setdefault(b,a)
    print('paint and stains with nothing under them:',sum(r[0] for r in R),'triangles',round(sum(r[1] for r in R)),'of',round(sum(r[2] for r in R)),'m2'); print([(k,inv.get(k),v) for k,v in C.most_common(12)])

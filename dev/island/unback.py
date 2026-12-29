"""unback.py <cells> <land.npz> <table> <hashnames> [write]: takes the asphalt backing away again where the new land itself lies under litter or stains (road paint keeps it)"""
import sys,glob,json,re,numpy as np; from concurrent.futures import ProcessPoolExecutor
B=13824
def init(l,t,h):
    global Z,X0,Y0,MARK,NM,LIT; q=np.load(l); Z,X0,Y0=q['z'].astype('f4'),int(q['x0']),int(q['y0']); m=json.load(open(t)); H=json.load(open(h)); NM={}; MARK=np.zeros(len(m['table']),bool); LIT=MARK.copy()
    for k,i in m['use'].items():
        if i>=0: n=H.get(k,k); NM.setdefault(i,n); LIT[i]|='litter' in n; MARK[i]|=bool(re.search('marking|roadline|crossing|parking',n))
def one(a):
    f,wr=a; q=dict(np.load(f)); k=q['k'].astype(int); w=np.flatnonzero(k==B)
    if not len(w): return 0,0.,0.,{}
    # every backing is a copy of a paint triangle in the same file: find whose
    key=lambda i:np.round(q['p'][i].reshape(-1,9)*1000).astype(np.int64); o=np.flatnonzero(k!=B); D={}
    lo,hi=q['p'][w].min((0,1)),q['p'][w].max((0,1)); o=o[(q['p'][o].min(1)>=lo-.01).all(1)&(q['p'][o].max(1)<=hi+.01).all(1)]
    for i,r in zip(o,map(bytes,key(o))): D.setdefault(r,int(k[i])%30000)
    src=np.array([D.get(bytes(r),-1) for r in key(w)]); p=q['p'][w].astype(float); c=np.concatenate([p,p.mean(1,keepdims=True)],1); x,y=c[...,0]-X0,c[...,1]-Y0; i,j=np.floor(y).astype(int),np.floor(x).astype(int); u,v=y-i,x-j; z=Z[i,j]*(1-u)*(1-v)+Z[i+1,j]*u*(1-v)+Z[i,j+1]*(1-u)*v+Z[i+1,j+1]*u*v
    near=(np.abs(c[...,2]-z)<.3).mean(1)>=.75; a_=np.linalg.norm(np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]),axis=1)/2; bad=(near|LIT[src])&(src>=0)&~MARK[src]; C={}
    for s,v_ in zip(src[bad],a_[bad]): n=NM.get(int(s),'?')[:26]; C[n]=C.get(n,0)+float(v_)
    if wr and bad.any():
        g=np.ones(len(k),bool); g[w[bad]]=False; np.savez(f,**{n:v[g] if len(v)==len(g) else v for n,v in q.items()})
    return int(bad.sum()),float(a_[bad].sum()),float(a_[src<0].sum()),C
if __name__=='__main__':
    import collections
    c,l,t,h=sys.argv[1:5]; F=glob.glob(c+'/*.npz')
    with ProcessPoolExecutor(4,initializer=init,initargs=(l,t,h)) as ex: R=list(ex.map(one,[(f,len(sys.argv)>5) for f in F],chunksize=8))
    C=collections.Counter(); [C.update(r[3]) for r in R]; print(c,'wrong backing',sum(r[0] for r in R),'triangles',round(sum(r[1] for r in R)),'m2; source unknown',round(sum(r[2] for r in R)),'m2',[(n,round(v)) for n,v in C.most_common(8)])

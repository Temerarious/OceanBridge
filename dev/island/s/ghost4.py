"""whole solid objects over the ground with no drawn object round them (the ground itself does not count) -> gnd/ghosts.npz: triangles to leave out per solid file"""
import sys,glob,os,json,numpy as np; sys.path[:0]=['isle/s','area/s','gnd']; import open_ground as O; from ghost import key; from concurrent.futures import ProcessPoolExecutor
S_='isle/all/out4/tmp/solid'; X,Y=-14474,5274; CELL=254; V=.5
def init():
    global LZ,X0,Y0,KP; L=np.load('isle/all/land_test2.npz'); LZ,X0,Y0=L['z'],int(L['x0']),int(L['y0']); KP=np.load('isle/all/out4/tmp/check.npz')['kept']
def ground(p):
    i,j=(p[:,1]).round().astype(int),(p[:,0]).round().astype(int); z=LZ[i-Y0,j-X0].astype(float); a,b=i-Y,j-X; ok=(a>=0)&(b>=0)&(a<KP.shape[0])&(b<KP.shape[1]); k=np.full(len(p),-np.inf); k[ok]=KP[a[ok],b[ok]]; k[~np.isfinite(k)]=-np.inf; return np.maximum(z,k)
def comps(t):
    v=np.round(t.reshape(-1,3)*50).astype(np.int64); _,i=np.unique(v,axis=0,return_inverse=True); i=i.reshape(-1,3); p=np.arange(i.max()+1)
    while True:                                     # lowest number spreads over shared corners
        m=p[i].min(1); q=p.copy(); np.minimum.at(q,i.ravel(),np.repeat(m,3)); q=q[q]
        if (q==p).all(): return p[i[:,0]]
        p=q
def cell(c):
    x,y=map(int,c.split('_')); lo,hi=np.array([x,y])*CELL-3.,np.array([x+1,y+1])*CELL+3.; P=[]
    for a in (-1,0,1):
        for b in (-1,0,1):
            for f in glob.glob(f'isle/all/out4/tmp/cells/{x+a}_{y+b}__*.npz'):
                p=np.load(f)['p'].astype(float)
                if a or b: p=p[(p[...,:2].max(1)>lo).all(1)&(p[...,:2].min(1)<hi).all(1)]
                P.append(p)
    q,_=O.samples(np.concatenate(P),.35); q=q[q[:,2]>ground(np.clip(q,[lo[0]-300,lo[1]-300,-99],[hi[0]+300,hi[1]+300,9999]))+.25]; drawn=np.unique(key(np.floor(q/V).astype(int))); F=sorted(glob.glob(f'{S_}/{c}__*.npy')); T=[np.load(f) for f in F]; w=np.repeat(np.arange(len(F)),[len(t) for t in T]); loc=np.concatenate([np.arange(len(t)) for t in T]); t=np.concatenate(T)
    if not len(t): return c,[],[]
    k=comps(t); s,i=O.samples(t,.35); h=s[:,2]-ground(s); al=np.bincount(np.unique(k,return_inverse=True)[1].ravel()[i],minlength=len(np.unique(k))); up=(h>.3); s,i,h=s[up],i[up],h[up]; hit=np.zeros(len(s),bool); g=np.floor(s/V).astype(int)
    for d in np.ndindex(3,3,3):
        r=np.flatnonzero(~hit)
        if not len(r) or not len(drawn): break
        kk=key(g[r]+np.array(d)-1); j=np.searchsorted(drawn,kk).clip(0,len(drawn)-1); hit[r]=drawn[j]==kk
    u,ki=np.unique(k,return_inverse=True); n=np.bincount(ki[i],minlength=len(u)); g=np.bincount(ki[i],hit,len(u)); tot=np.bincount(ki,minlength=len(u)); bad=(n>=4)&(n>=.6*al)&(g/np.maximum(n,1)<.15); out,drop=[],[]
    for b in np.flatnonzero(bad):
        m=ki==b; tt=t[m].reshape(-1,3); L=tt.min(0); H=tt.max(0); hb=h[ki[i]==b]
        if hb.min()>2.2 or (H[0]-L[0])*(H[1]-L[1])>1500: continue                    # hangs over the traffic: left alone
        out.append((*((L+H)/2-[-10850,9090,0]),*(H-L),float(hb.min()),float(hb.max()),float(g[b]/n[b]),int(tot[b]),os.path.basename(F[w[m][0]])[:-4].split('__')[1])); drop+=[(F[a],int(e)) for a,e in zip(w[m],loc[m])]
    return c,out,drop
if __name__=='__main__':
    C=sorted({os.path.basename(f).split('__')[0] for f in glob.glob(S_+'/*.npy')})
    with ProcessPoolExecutor(7,initializer=init) as ex: R=list(ex.map(cell,C))
    A=[o for r in R for o in r[1]]; json.dump(dict(objects=A,drop=[d for r in R for d in r[2]]),open('isle/all/ghosts4.json','w')); print('invisible objects',len(A),'triangles',sum(len(r[2]) for r in R))
    for o in sorted(A,key=lambda o:-o[3]*o[4]*o[5])[:40]: print([round(float(v),1) for v in o[:10]],o[10])
    print('near the drive:'); [print([round(float(v),1) for v in o[:10]],o[10]) for o in A if 150<o[0]<1100 and 2550<o[1]<2800]

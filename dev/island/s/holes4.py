import sys,glob,os,numpy as np; sys.path[:0]=['isle/s','area/s','gnd']; import open_ground as O; from concurrent.futures import ProcessPoolExecutor
X,Y=-14474,5274
def top(a):
    f,shape,solid=a; H,W=shape; p=(np.load(f) if solid else np.load(f)['p']).astype(float); r=np.full(H*W,-np.inf,'f4')
    if not len(p): return None
    g=np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]); p=p[np.abs(g[:,2])>.2*np.linalg.norm(g,axis=1)]
    if not len(p): return None
    q,_=O.samples(p,.6); c=np.rint(q[:,:2]-[X,Y]).astype(int); z=np.load('isle/all/out4/tmp/check.npz',mmap_mode='r'); ok=(c>=0).all(1)&(c[:,0]<W)&(c[:,1]<H); i=c[ok,1]*W+c[ok,0]; v=q[ok,2]; t=ZN.ravel()[i]; n=np.abs(v-t)<.5; u=np.unique(i[n]); return u
def init(): global ZN; ZN=np.load('isle/all/out4/tmp/check.npz')['zn']
if __name__=='__main__':
    c=np.load('isle/all/out4/tmp/check.npz'); zn=c['zn']; H,W=zn.shape; L=np.load('isle/all/land_test2.npz'); land=L['z'][Y-int(L['y0']):,X-int(L['x0']):][:H,:W]; e=20; want=np.isfinite(zn)
    with ProcessPoolExecutor(8,initializer=init) as ex:
        for name,fs,s in (('drawn',glob.glob('isle/all/out4/tmp/cells/*.npz'),0),('solid',glob.glob('isle/all/out4/tmp/solid/*.npy'),1)):
            have=(np.abs(land-zn)<.5)
            for u in ex.map(top,[(f,(H,W),s) for f in fs],chunksize=4):
                if u is not None: have.ravel()[u]=True
            hole=(want&~have)[e:-e,e:-e]; k=hole.sum(); b=hole[:-1,:-1]&hole[1:,:-1]&hole[:-1,1:]&hole[1:,1:]; ys,xs=np.nonzero(b); print(name,'metres of ground with nothing there',int(k),'of',int(want.sum()),'| 2x2 m holes',int(b.sum()),[(int(x+X+e+10850),int(y+Y+e-9090)) for x,y in list(zip(xs,ys))[::max(1,len(xs)//8)]][:8],flush=True)

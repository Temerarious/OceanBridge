"""solid 2x2 m holes: where, how steep, how deep to the next solid ground, and does it come from a left-out object?"""
import sys,glob,os,collections,json,numpy as np; sys.path[:0]=['isle/s','area/s','gnd']; import boxes,open_ground as O; from concurrent.futures import ProcessPoolExecutor
X,Y=-14474,5274; import boxes; assert len(boxes.ALL)==769
def init():
    global ZN,LZ; c=np.load('isle/all/out4/tmp/check.npz'); ZN=c[sys.argv[1]] if len(sys.argv)>1 else c['zn']; ZN=np.where(np.isfinite(ZN),ZN,np.nan); q=np.load('isle/all/land_test2.npz'); LZ=q['z'][Y-int(q['y0']):,X-int(q['x0']):]
def one(c):
    x,y=c; i0,j0=y*254-Y,x*254-X; zn=np.full((254,254),np.nan,'f4'); lz=np.full((254,254),-999.,'f4'); a,b=max(0,-i0),max(0,-j0); u=ZN[i0+a:max(0,i0+254),j0+b:max(0,j0+254)]; v=LZ[i0+a:max(0,i0+254),j0+b:max(0,j0+254)]; zn[a:a+u.shape[0],b:b+u.shape[1]]=u; lz[a:a+v.shape[0],b:b+v.shape[1]]=v; H,W=254,254; T=[]
    for a in (-1,0,1):
        for b in (-1,0,1):
            for f in glob.glob(f'isle/all/out4/tmp/solid/{x+a}_{y+b}__*.npy'):
                t=np.load(f).astype(float); t=t[(t[...,0].max(1)>x*254)&(t[...,0].min(1)<x*254+254)&(t[...,1].max(1)>y*254)&(t[...,1].min(1)<y*254+254)]; T.append(t)
    have=np.abs(lz-zn)<.5; near=np.full((H,W),99.)
    if T and sum(map(len,T)):
        t=np.concatenate(T); g=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]); t=t[np.abs(g[:,2])>.1*np.linalg.norm(g,axis=1)]; q,_=O.samples(t,.5); i,j=np.rint(q[:,1]-y*254).astype(int),np.rint(q[:,0]-x*254).astype(int); ok=(i>=0)&(j>=0)&(i<H)&(j<W); np.minimum.at(near,(i[ok],j[ok]),np.abs(q[ok,2]-zn[i[ok],j[ok]]))
    near=np.minimum(near,np.abs(lz-zn)); s=np.isfinite(zn)&(near>.5); k=s[:-1,:-1]&s[1:,:-1]&s[:-1,1:]&s[1:,1:]; r=[]
    gy,gx=np.gradient(np.where(np.isfinite(zn),zn,0)); sl=np.hypot(gy,gx)
    for i,j in zip(*np.nonzero(k)): r.append((x*254+j,y*254+i,float(zn[i,j]),float(near[i,j]),float(sl[i,j]),float(zn[i,j]-lz[i,j])))
    return r
if __name__=='__main__':
    with ProcessPoolExecutor(5,initializer=init) as ex: R=[v for r in ex.map(one,sorted(boxes.ALL),chunksize=4) for v in r]
    a=np.array(R or np.zeros((0,6))); np.save('isle/holes_'+(sys.argv[1] if len(sys.argv)>1 else 'zn')+'.npy',a); print(sys.argv[1:],'blocks',len(boxes.ALL),'holes',len(a),'over 2 m deep',int((a[:,3]>=2).sum()),'over 2 m and flatter than 35 deg',int(((a[:,3]>=2)&(a[:,4]<.7)).sum())); print('nearest solid within: 1 m',int((a[:,3]<1).sum()),'2 m',int((a[:,3]<2).sum()),'more',int((a[:,3]>=2).sum())); print('steeper than 45 deg',int((a[:,4]>1).sum())); print('land under it: below by m',np.percentile(a[:,5],[0,5,25,50,75,95,100]).round(2),'land ABOVE it',int((a[:,5]<0).sum()))
    C=collections.Counter(zip((a[:,0]//254).astype(int).tolist(),(a[:,1]//254).astype(int).tolist())); print(C.most_common(12))

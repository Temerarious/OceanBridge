"""lift.py <out>: the dirt tracks as a skin on the new land: every corner a little over the land (or its own height where the land stays below)"""
import sys,glob,os,numpy as np; sys.path[:0]=['isle/s','area/s','gnd']; import open_ground as O; from concurrent.futures import ProcessPoolExecutor
def init():
    global Z,X0,Y0,RD; import json; RD=np.zeros(65536,bool); RD[list(json.load(open('isle/roadmap.json'))['paved'].values())]=True; q=np.load('isle/all/land_test2.npz'); Z,X0,Y0=q['z'].astype('f4'),int(q['x0']),int(q['y0'])
def land(v):
    x,y=v[...,0]-X0,v[...,1]-Y0; i,j=np.floor(y/2).astype(int)*2,np.floor(x/2).astype(int)*2; a,b=(y-i)/2,(x-j)/2; z=[Z[i+p,j+q] for p in (0,2) for q in (0,2)]; bi=z[0]*(1-a)*(1-b)+z[1]*(1-a)*b+z[2]*a*(1-b)+z[3]*a*b
    t1=np.where(a+b<1,z[0]+(z[1]-z[0])*b+(z[2]-z[0])*a,z[3]+(z[2]-z[3])*(1-b)+(z[1]-z[3])*(1-a)); t2=np.where(a<b,z[0]+(z[1]-z[0])*b+(z[3]-z[1])*a,z[0]+(z[2]-z[0])*a+(z[3]-z[2])*b); return np.maximum(np.maximum(bi,t1),t2)
def noise(x,y):
    """slow and quick unevenness, the same in every cell"""
    return .5*(np.sin(x*.83+1.7*np.sin(y*.31))*np.sin(y*.71+1.3*np.sin(x*.27)))+.3*np.sin(x*2.1+y*1.3+np.sin(y*1.7))+.2*np.sin(x*3.7-y*4.3)
def inner(f):
    """metres from the outline of tracks and roads together, up to 2.5 m"""
    c=os.path.basename(f)[:-4]; x,y=map(int,c.split('_')); lo=np.array([x,y])*254-4.; hi=lo+262; m=262*4; M=np.zeros((m,m),bool)
    for a in (-1,0,1):
        for b in (-1,0,1):
            for g in glob.glob(f'isle/all/pre2/tmp/tracks/{x+a}_{y+b}.npz')+glob.glob(f'isle/all/pre2/tmp/cells/{x+a}_{y+b}__*.npz'):
                q=np.load(g); t=q['p'].astype(float); s=(t[...,:2].max(1)>lo).all(1)&(t[...,:2].min(1)<hi).all(1)
                if 'cells' in g: s&=RD[q['k']]
                if s.any(): v,_=O.samples(t[s],.17); i=np.floor((v[:,:2]-lo)*4).astype(int); i=i[((i>=0)&(i<m)).all(1)]; M[i[:,1],i[:,0]]=True
    M=O.ext(O.ext(M.astype(np.uint8),1,np.maximum),1,np.minimum); D=np.zeros((m,m),'f4')
    for r in range(10): D+=M*.25; P=np.pad(M,1); M=np.minimum.reduce([M,P[2:,1:-1],P[:-2,1:-1],P[1:-1,2:],P[1:-1,:-2]]) if r%2 else np.minimum.reduce([M,P[2:,1:-1],P[:-2,1:-1],P[1:-1,2:],P[1:-1,:-2],P[2:,2:],P[:-2,:-2],P[2:,:-2],P[:-2,2:]])
    return D,lo
def one(a):
    f,out=a; q=np.load(f); p,n,k=q['p'].astype(float),q['n'].astype(float),q['k']
    if not len(p): return 0,0,0
    for _ in range(8):
        L=np.max([np.linalg.norm(p[:,i]-p[:,(i+1)%3],axis=1) for i in range(3)],0); b=L>2.2
        if not b.any(): break
        # each long edge is halved alike on both sides, so no gaps open
        (P,N),K=O.halve([p[b],n[b]],k[b]); p,n,k=np.concatenate([p[~b],P]),np.concatenate([n[~b],N]),np.concatenate([k[~b],K])
    D,lo=inner(f); at=lambda v:D[tuple(np.floor((v[...,:2]-lo)*4).astype(int).clip(0,D.shape[0]-1)[...,i] for i in (1,0))]
    for _ in range(6):                              # finer along the outline
        L=np.max([np.linalg.norm(p[:,i]-p[:,(i+1)%3],axis=1) for i in range(3)],0); b=(L>.95)&(np.minimum(at(p).min(1),at(p.mean(1)))<1.6)
        if not b.any(): break
        (P,N),K=O.halve([p[b],n[b]],k[b]); p,n,k=np.concatenate([p[~b],P]),np.concatenate([n[~b],N]),np.concatenate([k[~b],K])
    z=land(p); edge=np.clip((at(p)-(.55+.45*noise(p[...,0],p[...,1])))/.6,0,1); d=z-p[...,2]; ok=(d<.6).all(1); lift=np.where(d>-.35,np.where(edge<1,np.minimum(np.maximum(p[...,2],z+.03),z+.03)*edge+(z-.06)*(1-edge),np.maximum(p[...,2],z+.03)),p[...,2]); p[...,2]=lift; ok&=~(edge==0).all(1); p,n,k=p[ok],n[ok],k[ok]
    np.savez(f'{out}/tmp/cells/{os.path.basename(f)[:-4]}__track.npz',p=p.astype('f8'),n=n.astype('<f4'),k=k.astype(np.uint16)); return len(q['p']),len(p),int((~ok).sum())
if __name__=='__main__':
    o=sys.argv[1]; F=glob.glob('isle/all/pre2/tmp/tracks/*.npz')
    with ProcessPoolExecutor(6,initializer=init) as ex: r=np.array(list(ex.map(one,[(f,o) for f in F])))
    print('track triangles',r[:,0].sum(),'->',r[:,1].sum(),'under the land and left out',r[:,2].sum())

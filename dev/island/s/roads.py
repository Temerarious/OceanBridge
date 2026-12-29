"""roads.py <pre tmp> <new objects tmp> <out tmp>: the 77 cells with GTA VI road materials, clean road edges, the objects that were missing and the full prop shapes
- loose natural layers that lie over a road are bent under it: the road's own edge is what is seen
- dirt tracks are also written apart (tracks/), later laid on the new land
- isle/all/earth.npy: metres where the land is painted as trodden earth (tracks and road shoulders)"""
import sys,os,glob,json,shutil,re,numpy as np; sys.path[:0]=['isle/s','area/s','gnd']; import open_ground as O; from concurrent.futures import ProcessPoolExecutor
MK=30000; X,Y,W,H=-14474,5274,7969,11553; CELL=254; Q=4             # Q: cells per metre of the road picture
def init():
    global KN,RM,ROAD,EDGE,TR,mt; mt=json.load(open('isle/match.json')); j=json.load(open('isle/roadmap.json')); KN=O.kinds('isle/match.json'); n=len(mt['table']); RM=np.arange(n+MK+1); TR=np.full(n+1,-1)
    for a,b in j['paved'].items(): RM[int(a)]=b; RM[int(a)+MK]=b+MK
    for a,b in j['track'].items(): TR[int(a)]=b
    [RM.__setitem__(int(a)+q,b+q) for a,b in j['other'].items() for q in (0,MK)]; ROAD=np.zeros(n+1,bool); ROAD[[int(v) for v in j['paved']]]=True; ROAD[list(j['paved'].values())]=True; EDGE=ROAD
def fan(t,step):
    q,i=O.samples(t,step); return q,i
def raster(t,x0,y0,n):
    """highest road at every quarter metre"""
    Z=np.full((n,n),-np.inf,'f4')
    if len(t):
        q,_=O.samples(t,.17); c=np.floor((q[:,:2]-[x0,y0])*Q).astype(int); ok=(c>=0).all(1)&(c<n).all(1); np.maximum.at(Z,(c[ok,1],c[ok,0]),q[ok,2].astype('f4'))
        for _ in range(2):                          # pinholes of the sampling
            P=np.pad(Z,1,constant_values=-np.inf); nb=np.stack([P[1:-1,2:],P[1:-1,:-2],P[2:,1:-1],P[:-2,1:-1]]); Z=np.where(~np.isfinite(Z)&(np.isfinite(nb).sum(0)>=3),nb.max(0),Z)
    return Z
def sink(p,n,k,Z,x0,y0):
    """bends what lies on a road under it; pieces wholly on the road go"""
    m=Z.shape[0]
    def at(v):
        c=np.floor((v[...,:2]-[x0,y0])*Q).astype(int); ok=(c>=0).all(-1)&(c<m).all(-1); c=c.clip(0,m-1); z=np.where(ok,Z[c[...,1],c[...,0]],-np.inf); d=v[...,2]-z; return z,np.isfinite(z)&(d>-.06)&(d<.40)
    if not len(k): return p.astype(float),n.astype(float),k   # if not len(w): return p
    P,N,K=[],[],[]; t,u,w=p.astype(float),n.astype(float),k
    for r in range(12):
        if not len(w): break
        a=t; s=np.concatenate([a,(a+np.roll(a,-1,1))/2,a.mean(1,keepdims=True),(a*.6+a.mean(1,keepdims=True)*.4)],1); on=at(s)[1]; L=np.max([np.linalg.norm(t[:,i]-t[:,(i+1)%3],axis=1) for i in range(3)],0)
        big=L>6; cut=((on.any(1)&~on.all(1)&(L>.7))|(big&on.any(1)&(L>.7)))&(r<11); q=on.all(1)&~cut; e=~cut&~q; v=t[e].copy(); z,o=at(v); v[...,2]=np.where(o,np.minimum(v[...,2],z-.07),v[...,2]); P.append(v); N.append(u[e]); K.append(w[e])
        if not cut.any(): break
        t,u,w=t[cut],u[cut],w[cut]; (t,u),w=O.halve([t,u],w)
    return np.concatenate(P),np.concatenate(N),np.concatenate(K)
def grow(Z,I,r):
    """fills empty cells from their neighbours, r cells far"""
    for _ in range(r):
        P=np.pad(Z,1,constant_values=np.nan); J=np.pad(I,1); e=~np.isfinite(Z)
        for a,b in ((0,1),(2,1),(1,0),(1,2)):
            z=P[a:a+Z.shape[0],b:b+Z.shape[1]]; i=J[a:a+Z.shape[0],b:b+Z.shape[1]]; t=e&np.isfinite(z)&~np.isfinite(Z); Z=np.where(t,z,Z); I=np.where(t,i,I)
    return Z,I
def layer(t,k,x0,y0,n):
    Z=np.full((n,n),np.nan,'f4'); I=np.zeros((n,n),np.int32)
    if len(t):
        q,i=O.samples(t,.15); c=np.floor((q[:,:2]-[x0,y0])*Q).astype(int); ok=(c>=0).all(1)&(c<n).all(1); o=np.flatnonzero(ok); o=o[np.argsort(q[o,2])]; Z[c[o,1],c[o,0]]=q[o,2]; I[c[o,1],c[o,0]]=k[i[o]]
    return Z,I
def smooth(p,n,k,c):
    """borders between the layers of one blended ground: smooth lines instead of whole triangles (each quarter metre takes the layer that is most round it)"""
    global LAY,FIX,CLS
    if 'LAY' not in globals():
        t=mt['table']; LAY=np.zeros(len(t)+1,bool); LAY[json.load(open('isle/layids.json'))]=True; LAY[[i_ for i_,v_ in enumerate(t) if v_.get('cut')]]=False; nk=np.load('isle/newk.npy'); nk=np.concatenate([nk,np.arange(len(nk),len(t)+1)]); i=np.arange(len(t)+1); CLS=np.where(KN[i]>0,nk[i],RM[i]); FIX=~LAY|np.array([ROAD[j] and bool(t[RM[j]].get('own')) if j<len(t) else True for j in i])
    x,y=map(int,c.split('_')); lo,hi=np.array([x,y])*CELL-3.,np.array([x+1,y+1])*CELL+3.; T_,TK=[],[]
    for a in (-1,0,1):
        for b in (-1,0,1):
            for f in glob.glob(f'{A_}/cells/{x+a}_{y+b}__*.npz'):
                q=np.load(f); t,kk=q['p'].astype(float),q['k'].astype(int); g=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]); s=(kk<MK)&(np.abs(g[:,2])>.7*np.linalg.norm(g,axis=1))&(LAY|ROAD)[kk%MK]&(t[...,:2].max(1)>lo).all(1)&(t[...,:2].min(1)<hi).all(1); T_.append(t[s]); TK.append(kk[s])
    T_,TK=np.concatenate(T_),np.concatenate(TK); m=(CELL+6)*Q
    if not len(T_): return p,n,k,0
    rd=ROAD[TK]; Z,I=layer(T_,TK,*lo,m); Zr,Ir=layer(T_[rd],TK[rd],*lo,m); u_=np.isfinite(Zr)&(KN[I]>0)&(Z-Zr<.4); Z=np.where(u_,Zr,Z); I=np.where(u_,Ir,I); Z,I=grow(Z,I,1); has=np.isfinite(Z); z=np.where(has,Z,-99.); even=has&(O.ext(z,1,np.maximum)-O.ext(z,1,np.minimum)<.4); C=np.where(has,CLS[I],-1); best=np.zeros((m,m),'f4'); win=np.full((m,m),-1); rep=np.zeros((m,m),np.int32)
    for q in np.unique(C[C>=0]):
        w=C==q; r_=np.flatnonzero(w.any(1)); c_=np.flatnonzero(w.any(0)); u=np.s_[max(0,r_[0]-14):r_[-1]+15,max(0,c_[0]-14):c_[-1]+15]; v=O.blur(w[u].astype('f4'),4.); b=v>best[u]; best[u]=np.where(b,v,best[u]); win[u]=np.where(b,q,win[u])
    NT=np.zeros(len(CLS)+1,bool); NT[13977:13981]=True; raw=np.full(len(CLS)+1,-1); u=np.unique(I[has]); f_=~FIX[u]; raw[CLS[u[f_]]]=u[f_]                 # a changeable material of each class
    b_=k%MK; fc=np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]); s=(k<MK)&LAY[b_]&~FIX[b_]&(np.abs(fc[:,2])>.7*np.linalg.norm(fc,axis=1)); P,N,K=[p[~s]],[n[~s]],[k[~s]]; t,u,w=p[s].astype(float),n[s].astype(float),k[s].astype(int); done=0
    def want(v,cl):
        q=np.floor((v[...,:2]-lo)*Q).astype(int).clip(0,m-1); i,j=q[...,1],q[...,0]; o=win[i,j]; return even[i,j]&(np.abs(Z[i,j]-v[...,2])<.1)&(o>=0)&(raw[o]>=0)&(o!=cl)&~(NT[o]&NT[cl]),raw[o]
    for rnd in range(9):
        if not len(w): break
        c0=t.mean(1,keepdims=True); v=np.concatenate([t*.92+c0*.08,(t+np.roll(t,-1,1))/2*.92+c0*.08,c0],1); off,to=want(v,CLS[w][:,None]); L=np.max([np.linalg.norm(t[:,i]-t[:,(i+1)%3],axis=1) for i in range(3)],0); cut=(off.any(1)&(~off.all(1)|(to!=to[:,:1]).any(1))|(L>5)&off.any(1))&(L>.65)&(rnd<8)
        e=~cut; v=t[e]; ww=w[e].copy(); f_,to=want(v.mean(1),CLS[ww]); ww[f_]=to[f_]; done+=int(f_.sum()); P.append(v); N.append(u[e]); K.append(ww); t,u,w=t[cut],u[cut],w[cut]
        if len(w): (t,u),w=O.halve([t,u],w)
    K=np.concatenate(K); assert (K>=0).all(); return np.concatenate(P).astype(p.dtype),np.concatenate(N).astype(n.dtype),K.astype(k.dtype),done
def near(c,fs):
    """road surfaces of the cell and 3 m round it"""
    x,y=map(int,c.split('_')); lo,hi=np.array([x,y])*CELL-3.,np.array([x+1,y+1])*CELL+3.; R=[]
    for a in (-1,0,1):
        for b in (-1,0,1):
            for f in glob.glob(f'{A_}/cells/{x+a}_{y+b}__*.npz'):
                q=np.load(f); s=ROAD[q['k']%MK]&(q['k']<MK); p=q['p'][s].astype(float)
                R.append(p[(p[...,:2].max(1)>lo).all(1)&(p[...,:2].min(1)<hi).all(1)])
    return np.concatenate(R),lo
def one(j):
    global A_; c,A_,B,C=j; init() if 'KN' not in globals() else None
    p,n,k=O.load(glob.glob(f'{A_}/cells/{c}__*.npz')); n0=len(p); p,n,k,sm=smooth(p,n,k,c); x_,y_=map(int,c.split('_')); R,lo=near(c,None); r_=ROAD[k%MK]&(k<MK); inn=lambda t:((t.mean(1)[:,:2]>=np.array([x_,y_])*CELL)&(t.mean(1)[:,:2]<np.array([x_+1,y_+1])*CELL)).all(1); R=np.concatenate([R[~inn(R)],p[r_].astype(float)]); f=np.cross(R[:,1]-R[:,0],R[:,2]-R[:,0]); R=R[np.abs(f[:,2])>.5*np.linalg.norm(f,axis=1)] if len(R) else R; Z=raster(R,*lo,(CELL+6)*Q); b=k%MK; nat=KN[b]>0; soft=(k>=MK)&~ROAD[b]
    loose=nat; q=sink(p[loose],n[loose],k[loose],Z,*lo); area=lambda t:float(np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1).sum()/2); d=area(p[loose])-area(q[0]); keep=~loose
    tr=TR[q[2]%MK]; s=(tr>=0)&(q[2]<MK); np.savez(f'{C}/tracks/{c}.npz',p=q[0][s],n=q[1][s],k=tr[s]); lift=q[0][s]
    P,N,K=[p[keep],q[0]],[n[keep],q[1]],[RM[k[keep]],q[2]]
    np.savez(f'{C}/cells/{c}__roads.npz',p=np.concatenate(P).astype(p.dtype),n=np.concatenate(N).astype(n.dtype),k=np.concatenate(K).astype(np.uint16))
    pts=[]                                          # painted earth: under tracks, beside roads
    for t,g in ((lift,1),(R,2)):
        if len(t): v,_=O.samples(t,.5); i=np.floor(v[:,:2]-[X,Y]).astype(int); o=(i>=0).all(1)&(i[:,0]<W)&(i[:,1]<H); pts.append((g,np.unique(i[o,1]*W+i[o,0])))
    return c,d,int(s.sum()),pts,n0,sum(map(len,P)),sm
if __name__=='__main__':
    A,B,C=sys.argv[1:]; [os.makedirs(f'{C}/{d}',exist_ok=True) for d in ('cells','solid','tracks')]; [os.remove(f) for d in ('cells','solid','tracks') for f in glob.glob(f'{C}/{d}/*')]
    CS=sorted({os.path.basename(f).split('__')[0] for f in glob.glob(A+'/cells/*.npz')}); E=np.zeros((H,W),np.uint8)
    with ProcessPoolExecutor(8,initializer=init) as ex: R=list(ex.map(one,[(c,A,B,C) for c in CS]))
    for r in R:
        for g,i in r[3]: E.ravel()[i]|=g
    np.save('isle/all/earth.npy',E); n=0
    for f in glob.glob(A+'/solid/*.npy'):
        if '__props' not in f: os.link(f,f'{C}/solid/{os.path.basename(f)}')
    for f in glob.glob('isle/all/newsolid/*.npy'):
        if os.path.exists(f) and os.path.basename(f).split('__')[0] in CS and len(np.load(f)): shutil.copy(f,f'{C}/solid/'); n+=1
    print('cells',len(R),'loose ground taken off the roads',round(sum(r[1] for r in R)),'m2; track triangles',sum(r[2] for r in R),'border pieces redrawn',sum(r[6] for r in R),'triangles',sum(r[4] for r in R),'->',sum(r[5] for r in R),'prop shapes in',n,'cells; earth',round((E>0).mean(),3))

"""bank.py <out folder> <match> <hashnames> <first ground id> <4 ids for dry,green,earth,sand> [box x0 y0 x1 y1] : steep and left-over natural ground.
Rock, grass and earth change along smooth, uneven lines instead of along whole triangles; next to the new land the mesh takes the land's own paint."""
import sys,os,glob,json,re,numpy as np; from concurrent.futures import ProcessPoolExecutor
sys.path[:0]=['isle/s','area/s','gnd']; import open_ground as O
Q=4; CUT=float(os.environ.get('LS_CUT','1.5')); CELL=254; PAD=8; MK=30000
ROCK=re.compile(r'rock|cliff|scree|ridge|breaker|boulder|stone|shale|eroded|canyon|mntearth|peak|roadcut|dirtscrub'); NOT=re.compile(r'wall|brick|pav|(?!roadcut)road|tile|concrete|roof|floor|sidewalk|decal|fence|kerb|build|house|plaster|tarmac|asphalt|cobble|step|door|window|prop_|_wood|metal')
def init(out,mf,hf,g):
    global A,ROCKS,G,W,PX,PY; A=out; G=np.array(g); m=json.load(open(mf)); H=json.load(open(hf)); T=m['table']; ROCKS=np.zeros(65536,bool)
    for k,i in m['use'].items():
        n=H.get(k,k)
        if i>=0 and ROCK.search(n) and not NOT.search(n) and not T[i].get('cut'): ROCKS[i]=True
    ROCKS[G]=False; W=np.load(out+'/tmp/paint_w.npy',mmap_mode='r'); PX,PY=-14474,5274
def wave(x,y,s):
    """slow and quick unevenness, one field for the whole island"""
    x,y=x/s,y/s; return .5*np.sin(x*.9+1.7*np.sin(y*.43)+.6)*np.sin(y*.8+1.4*np.sin(x*.37))+.3*np.sin(x*2.3+y*1.1+1.2*np.sin(y*1.9))+.2*np.sin(x*4.1-y*3.7+np.sin(x*2.9))
def steepok(t): f=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]); return np.abs(f[:,2])>.10*np.linalg.norm(f,axis=1)
def one(c):
    fs=glob.glob(f'{A}/tmp/cells/{c}__open.npz')
    if not fs: return 0,0,0,0,0,0
    d=dict(np.load(fs[0])); p,n,k=d['p'],d['n'],d['k'].astype(int); x,y=map(int,c.split('_')); lo=np.array([x,y])*CELL-float(PAD); m=(CELL+2*PAD)*Q; hi=lo+m/Q
    nat=(ROCKS|np.isin(np.arange(65536),G))[k]&(k<MK)&steepok(p.astype(float))
    if not nat.any(): return len(k),len(k),0,0,0,0
    T,K=[],[]
    for a in (-1,0,1):
        for b in (-1,0,1):
            for f in glob.glob(f'{A}/tmp/cells/{x+a}_{y+b}__open.npz'):
                q=np.load(f); kk=q['k'].astype(int); s=np.flatnonzero((ROCKS|np.isin(np.arange(65536),G))[kk]&(kk<MK)); t=q['p'][s].astype(float); s2=(t[...,:2].max(1)>lo).all(1)&(t[...,:2].min(1)<hi).all(1)&steepok(t); T.append(t[s2]); K.append(kk[s[s2]])
    T,K=np.concatenate(T),np.concatenate(K); Z=np.full(m*m,-np.inf,'f4'); I=np.full(m*m,-1,np.int32)
    q,i=O.samples(T,.16); j=np.floor((q[:,:2]-lo)*Q).astype(int); ok=((j>=0)&(j<m)).all(1); q,i,j=q[ok],i[ok],j[ok]; o=np.argsort(q[:,2],kind='stable'); at=j[o,1]*m+j[o,0]; Z[at]=q[o,2]; I[at]=K[i[o]]; Z=Z.reshape(m,m); I=I.reshape(m,m)
    xs=lo[0]+(np.arange(m)+.5)/Q; ys=lo[1]+(np.arange(m)+.5)/Q; X,Y=np.meshgrid(xs,ys); r=np.clip(ys-PY,0,W.shape[0]-1.01); e=np.clip(xs-PX,0,W.shape[1]-1.01); r0,e0=r.astype(int),e.astype(int); u,v=(r-r0)[:,None,None],(e-e0)[None,:,None]
    a_,b_=r0.min(),e0.min(); w=np.array(W[a_:r0.max()+2,b_:e0.max()+2,:3]).astype('f4')/255; w=np.concatenate([w,1-w.sum(2,keepdims=True)],2); r0=r0-a_; e0=e0-b_; P=(w[np.ix_(r0,e0)]*(1-u)*(1-v)+w[np.ix_(r0+1,e0)]*u*(1-v)+w[np.ix_(r0,e0+1)]*(1-u)*v+w[np.ix_(r0+1,e0+1)]*u*v).astype('f4')
    rock=(I>=0)&ROCKS[I.clip(0)]; ids=[int(i) for i in np.unique(I[rock])]; R=[O.blur((I==i).astype('f4'),3.6) for i in ids]; tot=sum(R) if R else np.zeros((m,m),'f4'); w1,w2=wave(X,Y,1.),wave(X+31,Y-17,.42); isrock=tot+.20*w1+.09*w2>.5
    for q_ in range(4): P[...,q_]+=.13*wave(X+97*q_,Y+53*q_,.9)
    names=np.array([int(g) for g in G]+ids); B=[r_+.10*wave(X+211*q_,Y,1.3) for q_,r_ in enumerate(R)]; rk=(tot+.20*w1+.09*w2-.5).astype('f4'); F=np.stack([P[...,q_] for q_ in range(4)]+[b_.astype('f4') for b_ in B],2); has=np.stack([r_>.02 for r_ in R],2) if R else None
    def grid(v): g=(v[...,:2]-lo)*Q-.5; g=g.clip(0,m-1.001); j=g.astype(int); return j[...,1],j[...,0],g[...,1]-j[...,1],g[...,0]-j[...,0]
    def bi(M,a,b,u,v):
        if M.ndim==3: u,v=u[...,None],v[...,None]
        return M[a,b]*(1-u)*(1-v)+M[a+1,b]*u*(1-v)+M[a,b+1]*(1-u)*v+M[a+1,b+1]*u*v
    def want(v):
        """the kind of ground at exact points, from fields without steps"""
        out=np.empty(v.shape[0],int)
        for s in range(0,len(v),400000):
            a,b,u,w_=grid(v[s:s+400000]); f=bi(F,a,b,u,w_); g=names[f[:,:4].argmax(1)]
            if ids: r_=np.where(has[a,b]|has[a+1,b+1],f[:,4:],-9.); g=np.where(bi(rk,a,b,u,w_)>0,names[4+r_.argmax(1)],g)
            out[s:s+400000]=g
        return out
    def near(t):
        c_=t.mean(1); j=np.floor((c_[:,:2]-lo)*Q).astype(int).clip(0,m-1); return np.abs(Z[j[:,1],j[:,0]]-c_[:,2])<1.6
    P_,N_,K_=[p[~nat]],[n[~nat]],[k[~nat]]; t,u_,w=p[nat].astype(float),n[nat].astype(float),k[nat].astype(int); on=near(t); first=len(w)
    V=want(t.reshape(-1,3)).reshape(-1,3); V[~on]=w[~on,None]
    long=lambda t:np.max([np.linalg.norm(t[:,i]-t[:,(i+1)%3],axis=1) for i in range(3)],0)
    for rnd in range(12):                          # two halves of a triangle become one again where that loses nothing
        N=len(w); r3=np.arange(3); q3=np.round(t*512).astype(np.int64); h=(q3[...,0]*73856093)^(q3[...,1]*19349663)^(q3[...,2]*83492791)
        h1=(h[:,(r3+1)%3]*1000003^h[:,(r3+2)%3]).ravel(); h2=(h[:,r3]*1000003^h[:,(r3+2)%3]).ravel()     # [A,M,C] and [M,B,C]
        o=np.argsort(h2,kind='stable'); at=np.searchsorted(h2[o],h1).clip(0,3*N-1); j=o[at]; hit=np.flatnonzero(h2[j]==h1); i1,s1=hit//3,hit%3; i2,s2=j[hit]//3,j[hit]%3
        A_,M_,C_=t[i1,s1],t[i1,(s1+1)%3],t[i1,(s1+2)%3]; B_=t[i2,(s2+1)%3]; Lm=np.maximum(np.linalg.norm(A_-B_,axis=1),np.maximum(np.linalg.norm(A_-C_,axis=1),np.linalg.norm(B_-C_,axis=1))); va,vm,vc,vb=V[i1,s1],V[i1,(s1+1)%3],V[i1,(s1+2)%3],V[i2,(s2+1)%3]
        same=(va==vm)&(va==vc)&(va==vb); na,nm,nb=u_[i1,s1],u_[i1,(s1+1)%3],u_[i2,(s2+1)%3]
        ok=(i1!=i2)&(on[i1]==on[i2])&(np.abs(A_+B_-2*M_).max(1)<.012)&(np.abs(M_-t[i2,s2]).max(1)<.006)&(np.abs(C_-t[i2,(s2+2)%3]).max(1)<.006)&(np.abs(na+nb-2*nm).max(1)<.2)&(Lm<np.where(same,9.,CUT))
        i1,i2,s1,s2=i1[ok],i2[ok],s1[ok],s2[ok]; rank=np.random.default_rng(rnd).permutation(len(i1)); best=np.full(N,len(i1)+1); np.minimum.at(best,i1,rank); np.minimum.at(best,i2,rank); g=(best[i1]==rank)&(best[i2]==rank); i1,i2,s1,s2=i1[g],i2[g],s1[g],s2[g]
        if len(i1)<N*.002: break
        nt=np.stack([t[i1,s1],t[i2,(s2+1)%3],t[i1,(s1+2)%3]],1); nn=np.stack([u_[i1,s1],u_[i2,(s2+1)%3],u_[i1,(s1+2)%3]],1); nv=np.stack([V[i1,s1],V[i2,(s2+1)%3],V[i1,(s1+2)%3]],1); keep=np.ones(N,bool); keep[i1]=keep[i2]=False
        t,u_,V,w,on=np.concatenate([t[keep],nt]),np.concatenate([u_[keep],nn]),np.concatenate([V[keep],nv]),np.concatenate([w[keep],w[i1]]),np.concatenate([on[keep],on[i1]])
    merged=len(w); d1=(V!=V[:,:1]).any(1); P_.append(t[~d1]); N_.append(u_[~d1]); K_.append(V[~d1,0]); t,u_,V=t[d1],u_[d1],V[d1]
    def cross(a,na,la,b,nb,lb):
        """where the ground changes along an edge; same point whichever triangle asks"""
        q_=np.round(a*512)-np.round(b*512); sw=(q_[:,0]>0)|((q_[:,0]==0)&((q_[:,1]>0)|((q_[:,1]==0)&(q_[:,2]>0)))); s_=sw[:,None]; a,b=np.where(s_,b,a),np.where(s_,a,b); na,nb=np.where(s_,nb,na),np.where(s_,na,nb); la=np.where(sw,lb,la); x0,x1=np.zeros(len(a)),np.ones(len(a))
        for _ in range(7): h=(x0+x1)/2; e=want(a+(b-a)*h[:,None])==la; x0,x1=np.where(e,h,x0),np.where(e,x1,h)
        h=((x0+x1)/2).clip(.04,.96)[:,None]; return a+(b-a)*h,na+(nb-na)*h
    if len(t):
        three=(V[:,0]!=V[:,1])&(V[:,1]!=V[:,2])&(V[:,0]!=V[:,2]); r=np.arange(len(t)); od=np.where(V[:,1]==V[:,2],0,np.where(V[:,0]==V[:,2],1,2)); a,b,c_=od,(od+1)%3,(od+2)%3; T1=~three
        g=lambda x,i:x[r,i][T1]
        m1,n1=cross(g(t,a),g(u_,a),g(V,a),g(t,b),g(u_,b),g(V,b)); m2,n2=cross(g(t,a),g(u_,a),g(V,a),g(t,c_),g(u_,c_),g(V,c_)); A1,B1,C1,a1,b1,c1=g(t,a),g(t,b),g(t,c_),g(u_,a),g(u_,b),g(u_,c_)
        P_+=[np.stack([A1,m1,m2],1),np.stack([m1,B1,C1],1),np.stack([m1,C1,m2],1)]; N_+=[np.stack([a1,n1,n2],1),np.stack([n1,b1,c1],1),np.stack([n1,c1,n2],1)]; K_+=[g(V,a),g(V,b),g(V,b)]
        t,u_,V=t[three],u_[three],V[three]
        if len(t):
            e=[cross(t[:,i],u_[:,i],V[:,i],t[:,(i+1)%3],u_[:,(i+1)%3],V[:,(i+1)%3]) for i in range(3)]; c0,n0=t.mean(1),u_.mean(1)
            for i in range(3): P_+=[np.stack([t[:,i],e[i][0],c0],1),np.stack([t[:,i],c0,e[(i+2)%3][0]],1)]; N_+=[np.stack([u_[:,i],e[i][1],n0],1),np.stack([u_[:,i],n0,e[(i+2)%3][1]],1)]; K_+=[V[:,i],V[:,i]]
    ar=lambda x:float(np.linalg.norm(np.cross(x[:,1]-x[:,0],x[:,2]-x[:,0]),axis=1).sum()/2); before=ar(p.astype(float)); p0,k0=len(p),len(k)
    d['p'],d['n'],d['k']=np.concatenate(P_).astype(p.dtype),np.concatenate(N_).astype(n.dtype),np.concatenate(K_).astype(d['k'].dtype); after=ar(d['p'].astype(float)); np.savez(f'{A}/tmp/banked_{c}.npz',**d); return p0,len(d['k']),abs(after-before)/before*1e6,len(ids),merged,first
if __name__=='__main__':
    a=sys.argv[1:]; g=[int(v) for v in a[3].split(',')]; C=sorted({os.path.basename(f).split('__')[0] for f in glob.glob(a[0]+'/tmp/cells/*__open.npz')})
    if len(a)>4: b=[float(v) for v in a[4:8]]; C=[c for c in C if (lambda x,y:x*254<b[2] and (x+1)*254>b[0] and y*254<b[3] and (y+1)*254>b[1])(*map(int,c.split('_')))]
    only=os.environ.get('LS_ONLY')
    if only: init(a[0],a[1],a[2],g); print(only,one(only)); sys.exit()
    with ProcessPoolExecutor(7,initializer=init,initargs=(a[0],a[1],a[2],g)) as ex: R=np.array(list(ex.map(one,C)))
    for c in C:                                    # only now: neighbours were read unchanged
        f=f'{a[0]}/tmp/banked_{c}.npz'
        if os.path.exists(f): os.replace(f,f'{a[0]}/tmp/cells/{c}__open.npz')
    print('cells',len(C),'triangles',R[:,0].sum(),'->',R[:,1].sum(),'natural',R[:,5].sum(),'merged to',R[:,4].sum(),'area off by at most (ppm)',R[:,2].max().round(1))

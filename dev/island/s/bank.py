"""bank.py <out folder> <match> <hashnames> <first ground id> <4 ids for dry,green,earth,sand> [box x0 y0 x1 y1] : steep and left-over natural ground.
Rock, grass and earth change along smooth, uneven lines instead of along whole triangles; next to the new land the mesh takes the land's own paint."""
import sys,os,glob,json,re,numpy as np; from concurrent.futures import ProcessPoolExecutor
sys.path[:0]=['isle/s','area/s','gnd']; import open_ground as O
Q=4; CELL=254; PAD=8; MK=30000
ROCK=re.compile(r'rock|cliff|scree|ridge|breaker|boulder|stone|shale|eroded|canyon|mntearth|peak'); NOT=re.compile(r'wall|brick|pav|road|tile|concrete|roof|floor|sidewalk|decal|lod$|fence|kerb|build|house|plaster|tarmac|asphalt|cobble|step|door|window|prop_|_wood|metal')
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
    if not fs: return 0,0,0,0
    d=dict(np.load(fs[0])); p,n,k=d['p'],d['n'],d['k'].astype(int); x,y=map(int,c.split('_')); lo=np.array([x,y])*CELL-float(PAD); m=(CELL+2*PAD)*Q; hi=lo+m/Q
    nat=(ROCKS|np.isin(np.arange(65536),G))[k]&(k<MK)&steepok(p.astype(float))
    if not nat.any(): return len(k),len(k),0,0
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
    ground=G[P.argmax(2)]; win=ground
    if R: best=np.array(ids)[np.argmax([r_+.10*wave(X+211*q_,Y,1.3)*(r_>.02) for q_,r_ in enumerate(R)],0)]; win=np.where(isrock,best,ground)
    def want(v,cur):
        j=np.floor((v[...,:2]-lo)*Q).astype(int).clip(0,m-1); a,b=j[...,1],j[...,0]; ok=np.abs(Z[a,b]-v[...,2])<1.6; return np.where(ok,win[a,b],cur)
    P_,N_,K_=[p[~nat]],[n[~nat]],[k[~nat]]; t,u_,w=p[nat].astype(float),n[nat].astype(float),k[nat]; ch=0; ar=0.
    for rnd in range(11):
        if not len(w): break
        c0=t.mean(1,keepdims=True); L=np.max([np.linalg.norm(t[:,i]-t[:,(i+1)%3],axis=1) for i in range(3)],0); mid=(t+np.roll(t,-1,1))/2; S=np.concatenate([t*.94+c0*.06,mid*.94+c0*.06,c0,(t+c0)/2],1); to=want(S,w[:,None]); mix=(to!=to[:,:1]).any(1); cut=((mix&(L>.70))|(L>5))&(rnd<10); e_=~cut; new=to[e_][:,6]; ch+=int((new!=w[e_]).sum()); P_.append(t[e_]); N_.append(u_[e_]); K_.append(new); t,u_,w=t[cut],u_[cut],w[cut]
        if len(w): (t,u_),w=O.halve([t,u_],w)
    d['p'],d['n'],d['k']=np.concatenate(P_).astype(p.dtype),np.concatenate(N_).astype(n.dtype),np.concatenate(K_).astype(d['k'].dtype); np.savez(f'{A}/tmp/banked_{c}.npz',**d); return len(k),len(d['k']),ch,len(ids)
if __name__=='__main__':
    a=sys.argv[1:]; g=[int(v) for v in a[3].split(',')]; C=sorted({os.path.basename(f).split('__')[0] for f in glob.glob(a[0]+'/tmp/cells/*__open.npz')})
    if len(a)>4: b=[float(v) for v in a[4:8]]; C=[c for c in C if (lambda x,y:x*254<b[2] and (x+1)*254>b[0] and y*254<b[3] and (y+1)*254>b[1])(*map(int,c.split('_')))]
    with ProcessPoolExecutor(8,initializer=init,initargs=(a[0],a[1],a[2],g)) as ex: R=np.array(list(ex.map(one,C)))
    for c in C:                                    # only now: neighbours were read unchanged
        f=f'{a[0]}/tmp/banked_{c}.npz'
        if os.path.exists(f): os.replace(f,f'{a[0]}/tmp/cells/{c}__open.npz')
    print('cells',len(C),'triangles',R[:,0].sum(),'->',R[:,1].sum(),'changed',R[:,2].sum(),'most rock kinds',R[:,3].max())

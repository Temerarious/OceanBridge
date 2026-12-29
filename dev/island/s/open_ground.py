"""GTA VI ground on the open land of a box: raises the Atlas land a little over GTA V's natural ground, keeps it under every road, floor and yard, and takes away the covered natural layers.
open_ground.py <x0 y0 x1 y1 world> <tmp in> <tmp out> <land_all> <yield> <match_own> <land out>"""
import sys,os,re,json,glob,time,numpy as np
from concurrent.futures import ProcessPoolExecutor
MASKED=30000; UP,UNDER=.03,.06
NAT=re.compile(r'scrub|dessand|desertgrnd|desgr|desmud|dessnd|grass|ridge|grvl|gravel|_uwg|uwsand|uwshell|lakebed|bchsand|sand_dune|moss|bush|scree|mudbank|wetland|mudcrack|lushsoil|bushyground|ground_|_ground|gnd|dirttrack|dirtedge|dirttr|earth|mototrack|riverbed|lakeshore|shale|forest|deshill|dryhills|sand_scrab|erodedbank|stonesdirt|veg|weed|soil|dirt|breaker|tranz|peak')
KEEP=re.compile(r'road|tarmac|freeway|concrete|marking|pave|wall|roof|brick|wood|metal|rail|kerb|curb|tile|floor|crack(?!ed)|damage|decal|stain|splat|grime|water|graf|bridge|sidewalk|asphalt|door|window|plaster|paint|rust|sign|fence|trash|litter|carpet|build|lod$')
SCRUB=re.compile(r'scrub|grass|moss|bush|lush|veg|weed|forest|wetland'); PEB=re.compile(r'grvl|gravel|stone|scree|_uwg|shale|rubble|lakebed|ridge|breaker|shell|peak'); EARTH=re.compile(r'dirttrack|dirttr|mud|earth|mototrack|dirtedge|erodedbank|soil|_dirt')
def kinds(f):
    m=json.load(open(f)); n=len(m['table']); K=np.zeros(n+1,np.uint8)     # 0 kept, 1 scrub, 2 pebbles, 3 earth, 4 sand
    HN=json.load(open('isle/hashnames.json')) if os.path.exists('isle/hashnames.json') else {}; MUST=re.compile(r'wetmudcrack|mudcracked|mudfine|dykesand|dykestones|dykerocks|rnbj_mud_|resmuddry|desstones|agrditch|ns_ground_|mxtmud|mudsteps|ridgescrub|moss_d|lakerubblerock')
    for k,i in m['use'].items():
        k=HN.get(k,k); must=bool(MUST.search(k))
        bank=must or 'railbank' in k
        if i<0 or i>=13_295 or not bank and (not NAT.search(k) or KEEP.search(k)): continue
        v=2 if 'railbank' in k or re.search('stones|rocks|rubblerock',k) and must else 3 if EARTH.search(k) else 2 if PEB.search(k) else 1 if SCRUB.search(k) else 4; K[i]=v
        t=m.get('twin') or {}
        if str(i) in t and t[str(i)]<n: K[t[str(i)]]=v
    return K
sys.path.insert(0,'isle/s'); import town; assert town.__file__.replace(chr(92),'/').endswith('isle/s/town.py'),town.__file__; kinds=town.kinds
def samples(t,step):
    a=np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)/2; L=np.max([np.linalg.norm(t[:,i]-t[:,(i+1)%3],axis=1) for i in range(3)],0)
    n=np.maximum(np.ceil(a/step**2*1.4),np.ceil(L/step)).astype(int).clip(3,40000); r=np.random.default_rng(5); i=np.repeat(np.arange(len(t)),n); u,v=r.random((2,len(i))); f=u+v>1; u[f],v[f]=1-u[f],1-v[f]
    return t[i,0]+(t[i,1]-t[i,0])*u[:,None]+(t[i,2]-t[i,0])*v[:,None],i
def init(*a):
    global X,Y,W,H,G,K,OUT,Z,FREE,NEWK; global EA,RIDGE; RIDGE=np.load('isle/ridge.npy') if a[7] else None; NEWK=np.load(os.environ['GND_NEWK']) if os.environ.get('GND_NEWK') else None; EA=np.load(a[6]+'/earth2.npy',mmap_mode='r') if a[7] else None; X,Y,W,H,g,K,OUT,z,fr=a; G=np.load(g,mmap_mode='r'); Z=np.load(z,mmap_mode='r') if z else None; FREE=np.load(fr,mmap_mode='r') if fr else None
def load(fs):
    S=[np.load(f) for f in fs]; return [np.concatenate([s[c] for s in S]) for c in 'pnk']
def cellof(p):
    c=np.rint(p[:,:2]-[X,Y]).astype(int); ok=(c>=0).all(1)&(c[:,0]<W)&(c[:,1]<H); return ok,c[:,1]*W+c[:,0]
def measure(fs):
    p,n,k=load(fs); p=p.astype(float); k=k%MASKED; f=np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]); fl=np.abs(f[:,2])>.35*np.linalg.norm(f,axis=1); p,k=p[fl],k[fl]
    q,i=samples(p,.6); ok,c=cellof(q); q,i,c=q[ok],i[ok],c[ok]; m=K[k[i]]; d=q[:,2]-G.ravel()[c]; near=(d>-1.6)&(d<1.6); q,c,m=q[near],c[near],m[near]
    nat=m>0; o=np.lexsort((q[nat,2],c[nat])); cn,zn,mn=c[nat][o],q[nat,2][o],m[nat][o]; e=np.r_[cn[1:]!=cn[:-1],True] if len(cn) else np.zeros(0,bool)
    # paint: the share of each kind near the top of the cell is taken later by blurring, the topmost is enough here
    return cn[e],zn[e].astype('f4'),mn[e],c[~nat],q[~nat,2].astype('f4')
def blur(a,s):
    r=int(3*s); w=np.exp(-.5*(np.arange(-r,r+1)/s)**2); w/=w.sum()
    for ax in (0,1):
        q=np.pad(a,[(r,r) if i==ax else (0,0) for i in (0,1)],'edge'); o=np.zeros_like(a)
        for j,v in enumerate(w): o+=v*np.take(q,range(j,j+a.shape[ax]),ax)
        a=o
    return a
def ext(a,r,f):
    for ax in (0,1):
        o=a.copy()
        for s in range(1,r+1):
            A=[slice(None)]*2; B=[slice(None)]*2; A[ax]=slice(s,None); B[ax]=slice(None,-s); o[tuple(B)]=f(o[tuple(B)],a[tuple(A)]); o[tuple(A)]=f(o[tuple(A)],a[tuple(B)])
        a=o
    return a
def surf(p):
    """the 2 m land at points, and whether all four corners are free"""
    x,y=(p[...,0]-X)/2,(p[...,1]-Y)/2; i,j=np.floor(y).astype(int),np.floor(x).astype(int); ok=(i>=0)&(j>=0)&(i<Z.shape[0]-1)&(j<Z.shape[1]-1); i,j=i.clip(0,Z.shape[0]-2),j.clip(0,Z.shape[1]-2); u,v=y-i,x-j
    z=Z[i,j]*(1-u)*(1-v)+Z[i+1,j]*u*(1-v)+Z[i,j+1]*(1-u)*v+Z[i+1,j+1]*u*v; return z,ok&FREE[i,j]&FREE[i+1,j]&FREE[i,j+1]&FREE[i+1,j+1]
def covered(p,low=.6,high=.6):
    """per triangle: how much of it lies at the new land where that is free"""
    if not len(p): return np.zeros(0)
    q,i=samples(p.astype(float),1.0); z,fr=surf(q); d=z-q[:,2]; good=fr&(d>-low)&(d<high); return np.bincount(i,good,len(p))/np.bincount(i,minlength=len(p))
def regions(X,Y,W,H):
    """per metre: a block that is built here; the finished desert (its land stays); within 12 m of a city block"""
    sys.path.insert(0,'isle/s'); import boxes as b; C=254; g=lambda S:np.array([[(x,y) in S for x in range(-70,10)] for y in range(10,80)]); cx=np.floor((np.arange(W)+X)/C).astype(int)+70; cy=np.floor((np.arange(H)+Y)/C).astype(int)-10; at=lambda S:g(S)[np.ix_(cy,cx)]
    P=json.load(open('@GAME_MODS@/plugins/gta6-ocean-bridge/addons/10_ls_city.json'))['props']; city={(int(q[1].replace('m','-')),-int(q[2].replace('m','-'))) for q in (p['name'].split('_') for p in P)}
    D=np.zeros((H,W),bool); r=b.R_; D[b.DES[1]+r-Y:b.DES[3]-r-Y+1,b.DES[0]+r-X:b.DES[2]-r-X+1]=True; return at(b.ALL),D,ext(at(city).astype(np.uint8),12,np.maximum)>0
def halve(t,w):
    """cuts triangles in two through their longest side; t: list of arrays per corner"""
    L=np.stack([np.linalg.norm(t[0][:,i]-t[0][:,(i+1)%3],axis=1) for i in range(3)],1); e=L.argmax(1); r=np.arange(len(e)); a,b,c=e,(e+1)%3,(e+2)%3; out=[]
    for x in t:
        A,B,C=x[r,a],x[r,b],x[r,c]; M=(A+B)/2; out.append(np.concatenate([np.stack([A,M,C],1),np.stack([M,B,C],1)]))
    return out,np.concatenate([w,w])
def clean(job):
    """leaves out the natural layers the new land covers"""
    fs,name=job; p,n,k=load(fs); dt=p.dtype; nat=K[k%MASKED]>0; f=np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]); ok=nat&(np.abs(f[:,2])>.35*np.linalg.norm(f,axis=1)); area=float(np.linalg.norm(f[ok],axis=1).sum()/2)
    P,N,Q=[p[~ok]],[n[~ok]],[k[~ok]]; t,w=[p[ok].astype(float),n[ok].astype(float)],k[ok]; left=0
    for r in range(9):
        if not len(w): break
        s=covered(t[0]); L=np.max([np.linalg.norm(t[0][:,i]-t[0][:,(i+1)%3],axis=1) for i in range(3)],0); cut=(s>.02)&(s<.98)&(L>3.0)&(r<8); stay=~cut&(s<.98)
        P.append(t[0][stay].astype(dt)); N.append(t[1][stay].astype(n.dtype)); Q.append(w[stay]); left+=float(np.linalg.norm(np.cross(t[0][stay][:,1]-t[0][stay][:,0],t[0][stay][:,2]-t[0][stay][:,0]),axis=1).sum()/2)
        t,w=halve([t[0][cut],t[1][cut]],w[cut])
    Q=np.concatenate(Q); P=np.concatenate(P); c=np.floor(P.mean(1)[:,:2]-[X+16,Y+16]); ib=(c>=0).all(1)&(c[:,0]<W-33)&(c[:,1]<H-33)
    if NEWK is not None: r_=np.cross(P[:,1]-P[:,0],P[:,2]-P[:,0]); hold=RIDGE[Q%MASKED]&(np.abs(r_[:,2])<.80*np.linalg.norm(r_,axis=1)); Q=np.where(ib&~hold,NEWK[Q%MASKED]+(Q//MASKED)*MASKED,Q).astype(k.dtype)
    if os.environ.get('GND_EARTH'):                 # what is left of the old layers beside tracks and roads is trodden earth too
        E=EA; q=np.floor(P.mean(1)[:,:2]-[X,Y]).astype(int); o=(q>=0).all(1)&(q[:,0]<W)&(q[:,1]<H); q=q.clip(0,[W-1,H-1]); s=o&(E[q[:,1],q[:,0]]>0)&(Q%MASKED>=13977)&(Q%MASKED<=13980); Q=np.where(s,13979+(Q//MASKED)*MASKED,Q).astype(k.dtype)
    P=[P]; np.savez(f'{OUT}/cells/{name}__open.npz',p=P[0],n=np.concatenate(N),k=Q); return area,left,len(p),sum(map(len,P))
def clean_solid(f):
    t=np.load(f); m=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]); fl=np.abs(m[:,2])>.35*np.linalg.norm(m,axis=1); s=np.zeros(len(t)); s[fl]=covered(t[fl],.3,.5); np.save(f'{OUT}/solid/{os.path.basename(f)}',t[s<.98]); return len(t),int((s>=.98).sum())
def main():
    a=sys.argv[1:]; bx=[int(v) for v in a[:4]]; tin,tout,la,ly,mt,lo=a[4:]; t0=time.time(); say=lambda *x:print(round(time.time()-t0),'s',*x,flush=True)
    e=16; X,Y=bx[0]-e,bx[1]-e; W,H=bx[2]-bx[0]+2*e+1,bx[3]-bx[1]+2*e+1; L=np.load(la); Q=np.load(ly); x0,y0=int(Q['x0']),int(Q['y0']); cut=np.s_[Y-y0:Y-y0+H,X-x0:X-x0+W]
    g=L['z'][cut].astype('f4'); np.save(tout+'/g.npy',g); zy=Q['z']; kind=Q['kind']; old=zy[cut].astype('f4'); K_=kinds(mt); say('read')
    J={}
    for f in glob.glob(tin+'/cells/*.npz'): J.setdefault(os.path.basename(f).split('__')[0],[]).append(f)
    zn=np.full(W*H,-np.inf,'f4'); mn=np.zeros(W*H,np.uint8); kc,kz=[],[]
    with ProcessPoolExecutor(9,initializer=init,initargs=(X,Y,W,H,tout+'/g.npy',K_,tout,None,None)) as ex:
        for c,z,m,c2,z2 in ex.map(measure,J.values()):
            u=z>zn[c]; zn[c[u]]=z[u]; mn[c[u]]=m[u]; kc.append(c2); kz.append(z2)
    kc,kz=np.concatenate(kc),np.concatenate(kz); has=np.isfinite(zn); say('measured; natural ground at',f'{has.mean():.1%}')
    ok=~has[kc]|((kz>zn[kc]-.12)&(kz<zn[kc]+1.0)); kept=np.full(W*H,np.inf,'f4'); np.minimum.at(kept,kc[ok],kz[ok]); zn,mn,has,kept=(v.reshape(H,W) for v in (zn,mn,has,kept))
    for _ in range(2):                              # single metres the samples missed
        f=np.pad(np.where(has,zn,0),1); h=np.pad(has.astype('f4'),1); sm=sum(np.roll(f,(i,j),(0,1)) for i in (-1,0,1) for j in (-1,0,1))[1:-1,1:-1]; ct=sum(np.roll(h,(i,j),(0,1)) for i in (-1,0,1) for j in (-1,0,1))[1:-1,1:-1]
        g_=~has&(ct>=5)&~np.isfinite(kept); zn=np.where(g_,sm/np.maximum(ct,1),zn); lab=np.stack([sum(np.roll(np.pad((mn==q)*1,1),(i,j),(0,1)) for i in (-1,0,1) for j in (-1,0,1))[1:-1,1:-1] for q in (1,2,3,4)]).argmax(0)+1; mn=np.where(g_,lab,mn).astype(np.uint8); has=has|g_
    lowk=ext(kept,2,np.minimum)-UNDER; fill=np.where(has,zn,-np.inf)
    hi=ext(np.where(has,zn,-np.inf),1,np.maximum); lw=ext(np.where(has,zn,np.inf),1,np.minimum); q_=np.pad(np.where(has,zn,np.nan),1,constant_values=np.nan); bend=np.fmax(np.abs(np.nan_to_num(q_[2:,1:-1]+q_[:-2,1:-1]-2*q_[1:-1,1:-1])),np.abs(np.nan_to_num(q_[1:-1,2:]+q_[1:-1,:-2]-2*q_[1:-1,1:-1]))); steep=((hi-lw)>1.5)&(((hi-lw)>2.7)|(ext(bend,1,np.maximum)>.75)); near=ext(np.where(has,1,0),0,np.maximum)>0
    OWN,DES,CITY=regions(X,Y,W,H); inside=OWN&~DES; dz=np.load('gnd/land_test2.npz')['z'][cut].astype('f4'); old=np.where(DES,dz,old); np.save(tout+'/earth2.npy',ext((np.load(os.environ['GND_EARTH'])>0).astype(np.uint8),2,np.maximum)); want=zn+UP; free=has&~steep&inside&(want<=lowk); beside=has&~steep&inside&~free
    new=np.where(free,want,np.where(beside,np.maximum(old,lowk),old)); new=np.where(beside&~np.isfinite(lowk),old,new); new=np.where(CITY,np.minimum(new,old),new).astype('f4'); free&=~CITY|(new>=want-.02); free|=DES&has&~steep&(np.abs(old-want)<.12)
    del hi,lw,want,near,lowk,dz
    B=np.s_[e:H-e,e:W-e]; b=new[B]                  # the box's rim joins neighbours with a point every 4 m; inside, straight between the points of 2 m
    for v in (b[0],b[-1],b[:,0],b[:,-1]): v[2::4]=(v[0:-2:4]+v[4::4])/2
    b[1::2,::2]=(b[:-1:2,::2]+b[2::2,::2])/2; b[:,1::2]=(b[:,:-1:2]+b[:,2::2])/2
    say('free',f'{free.mean():.1%}','beside kept',f'{beside.mean():.1%}','steep',f'{(has&steep).mean():.1%}')
    np.save(tout+'/z2.npy',new[::2,::2]); np.save(tout+'/free2.npy',free[::2,::2])
    for d in ('cells','solid'): os.makedirs(f'{tout}/{d}',exist_ok=True); [os.remove(f) for f in glob.glob(f'{tout}/{d}/*')]
    ls=glob.glob(tin+'/solid/*.npy')
    with ProcessPoolExecutor(9,initializer=init,initargs=(X,Y,W,H,tout+'/g.npy',K_,tout,tout+'/z2.npy',tout+'/free2.npy')) as ex:
        r=np.array(list(ex.map(clean,[(v,n) for n,v in J.items()]))); s=np.array(list(ex.map(clean_solid,ls,chunksize=8)))
    say(f'natural layers {r[:,0].sum()/1e6:.2f} km2, left {r[:,1].sum()/1e6:.2f}; triangles {int(r[:,2].sum())} -> {int(r[:,3].sum())}; solid {s[:,0].sum()} minus {s[:,1].sum()}')
    # how it looks: soft shares of the four paints, with a slow and a fast unevenness so that no edge runs straight
    rng=np.random.default_rng(3); no=lambda s:(lambda v:(v-v.mean())/v.std())(blur(rng.standard_normal((H,W)).astype('f4'),s)); base=np.stack([(mn==i).astype('f4') for i in (1,2,3,4)]); cov=blur(has.astype('f4'),2.5)+1e-3
    P=np.stack([blur(b,2.2)/cov for b in base]); n1,n2=no(9),no(3); no_=(1-P.sum(0)).clip(0,1); low_=blur((new<1.2).astype('f4'),3); P[0]+=no_*(1-low_); P[3]+=no_*low_; mix=np.clip(.16+.20*n1+.10*n2,0,.6); mi2=np.clip(.10+.16*n1+.12*n2,0,.45); fl=np.clip(.05+.10*n2-.05*n1,0,.3); s0=P[0]*(1-mi2-fl)+P[1]*mix; peb=P[1]*(1-mix)+P[0]*mi2; P[2]=P[2]*np.clip(.92+.08*n2,0,1)+P[0]*fl
    if os.environ.get('GND_EARTH'):
        E=np.load(os.environ['GND_EARTH']); t_=blur(ext((E&1>0).astype('f4'),1,np.maximum),1.1); r_=.8*blur(ext((E&2>0).astype('f4'),2,np.maximum),1.4); ee=np.maximum(t_,np.clip(r_*1.25+.16*n2*(r_>.03)*(r_<.95),0,1)*.96).clip(0,1); s0=s0*(1-ee); peb=peb*(1-ee); P=P*(1-ee); P[2]+=ee
    R=np.stack([s0,peb,P[2]]).clip(0,1); R/=np.maximum(R.sum(0),1); Wt=np.zeros((H,W,4),np.uint8); Wt[...,:3]=np.rint(R.transpose(1,2,0)*255); Wt[...,3]=255
    zy=zy.copy(); zy[cut]=new; np.savez(lo,z=zy.astype('f4'),kind=kind,x0=x0,y0=y0); np.savez(tout+'/paint.npz',W=Wt,X=X,Y=Y); np.save(tout+'/paint_w.npy',Wt)
    np.savez(tout+'/check.npz',kept=kept,zn=zn,free=free,new=new,mn=mn)
    # the promise: the drawn land never above a kept surface
    init(X,Y,W,H,tout+'/g.npy',K_,tout,tout+'/z2.npy',tout+'/free2.npy'); c=kc[ok]; i,j=np.divmod(c,W); z_,_=surf(np.stack([j+X,i+Y],1).astype(float)); d=z_-kz[ok]; o=(d>0)&(i>e)&(i<H-e)&(j>e)&(j<W-e)
    was=old.ravel()[c]-kz[ok]; say('kept surface points',len(c),'land above them: now',int(o.sum()),'before',int(((was>0)&(i>e)&(i<H-e)&(j>e)&(j<W-e)).sum()),'highest',round(float(d[o].max()) if o.any() else 0,2)); print('paint shares',(R.mean((1,2))).round(2),'sand',round(float(1-R.sum(0).mean()),2))
if __name__=='__main__': main()

"""(tiles.py for the whole island: heights from rest/land_all.npz, buildings of the city and of the countryside)
Los Santos and its bridge on the game's pause map and minimap: tiles.py <out> [whole]
Draws only the land that stands in the game so far; with "whole" all of GTA V's land, for when the rest is in.
Runs in <scratch>/mm; <out>/new goes to mods/stream/addon/lsmap, <out>/replace to mods/stream/lsmap."""
import sys,os,glob,math,json,pickle,re,collections,time
import numpy as np
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,r'@REF@/ref/map_tools/AtlasVI/source/builder')
import mapart
from mapart import Mesh,SIDE,name,make
from PIL import Image
OLD=(10520.,-1320.); NEW=(-10850.,9090.); SH=(NEW[0]-OLD[0],NEW[1]-OLD[1])
WHOLE=True
X0,X1,Y0,Y1=-14,-5,4,17                 # squares [ )
URBAN=bytes((0,5,0,0))
def moulds():
    d={}
    for k,p in (('water','minimap_n08w04_3d01_water_std'),('terrain','minimap_n10w05_3d01_terrain_std'),('routes','minimap_n08w05_3d01_routes_std')): d[k]=open(f'src/{p}.zdd/{p}.#dd','rb').read()
    d['buildings']=open('src/minimap_s01w04_3d01_buildings_std.#dd','rb').read(); return d
def raster(f):
    """highest point of every 4 m cell under the triangles of one file (world as now)"""
    z=np.load(f); p=z['p']; new='/rest/' in f.replace('\\','/'); S=(0.,0.) if new else SH
    if new: p=p[~NAT[z['k']%30000]]
    if not len(p): return np.zeros(0,int),np.zeros(0,np.float32)
    e=np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]); a=np.linalg.norm(e,axis=1)/2
    n=np.clip((a/2.5).astype(int)+1,1,4000); i=np.repeat(np.arange(len(p)),n)
    r=np.random.default_rng(1).random((len(i),2)); s=r.sum(1)>1; r[s]=1-r[s]
    q=p[i,0]+(p[i,1]-p[i,0])*r[:,:1]+(p[i,2]-p[i,0])*r[:,1:]; q=np.concatenate([q,p.reshape(-1,3)])
    x=np.floor((q[:,0]+S[0]-X0*SIDE)/4).astype(int); y=np.floor((q[:,1]+S[1]-Y0*SIDE)/4).astype(int)
    W,H=(X1-X0)*256,(Y1-Y0)*256; ok=(x>=0)&(y>=0)&(x<W)&(y<H); c=(y*W+x)[ok]; h=q[ok,2]
    o=np.lexsort((h,c)); c,h=c[o],h[o]; l=np.r_[c[1:]!=c[:-1],True] if len(c) else np.zeros(0,bool)
    return c[l],h[l].astype(np.float32)
def grow(m,r):                            # distance rings by repeated blurless growth, 8 m cells
    d=np.full(m.shape,99.,np.float32); d[m]=0
    for _ in range(r):
        q=np.pad(d,1,'edge'); d=np.minimum.reduce([d,q[:-2,1:-1]+1,q[2:,1:-1]+1,q[1:-1,:-2]+1,q[1:-1,2:]+1,q[:-2,:-2]+1.41,q[:-2,2:]+1.41,q[2:,:-2]+1.41,q[2:,2:]+1.41])
    return d
def lift(a,shape,mode=Image.BICUBIC): return np.asarray(Image.fromarray(a.astype(np.float32)).resize((shape[1],shape[0]),mode))
def ground():
    """8 m grid with one square more all round: height, land yes/no (soft)"""
    q=np.load('../g5hm.npz'); z=q['z']; ox,oy=q['mn'][:2]
    R=np.zeros_like(z,bool)
    for a,b,c,d in json.load(open('../g5strips.json')): R[int((b-oy)//50):int((d-oy)//50),int((a-ox)//50):int((c-ox)//50)]=1
    z=np.where(R,z,0)
    H8,W8=(Y1-Y0+2)*128,(X1-X0+2)*128
    gx=((X0-1)*SIDE+8*np.arange(W8)-NEW[0]-ox)/50-.5; gy=((Y0-1)*SIDE+8*np.arange(H8)-NEW[1]-oy)/50-.5
    def at(a):
        a=np.pad(a.astype(np.float32),1); x=np.clip(gx+1,0,a.shape[1]-1.001); y=np.clip(gy+1,0,a.shape[0]-1.001); i,j=x.astype(int),y.astype(int); u,v=(x-i)[None],(y-j)[:,None]
        return (a[j][:,i]*(1-u)+a[j][:,i+1]*u)*(1-v)+(a[j+1][:,i]*(1-u)+a[j+1][:,i+1]*u)*v
    low=np.minimum.reduce([np.roll(np.roll(z,a,0),b,1) for a in (-1,0,1) for b in (-1,0,1)])
    return at(np.maximum(low,z*.6)),at(R)
def city(h,m):
    q=np.load(LAND); Z=q['z']; x0,y0=float(q['x0']),float(q['y0']); H8,W8=h.shape
    wx=(X0-1)*SIDE+8*np.arange(W8); wy=(Y0-1)*SIDE+8*np.arange(H8); ix,iy=np.rint(wx-x0).astype(int),np.rint(wy-y0).astype(int)
    a=(ix>=0)&(ix<Z.shape[1]); b=(iy>=0)&(iy<Z.shape[0]); s=np.full(h.shape,-30.,np.float32); s[np.ix_(b,a)]=Z[np.ix_(iy[b],ix[a])]
    low=s<.5; sea=np.zeros_like(low); sea[[0,-1]]=low[[0,-1]]; sea[:,[0,-1]]=low[:,[0,-1]]      # hollows inland are not the sea
    for _ in range(4000):
        g=np.pad(sea,1); n=low&(g[:-2,1:-1]|g[2:,1:-1]|g[1:-1,:-2]|g[1:-1,2:]|sea)
        if (n==sea).all(): break
        sea=n
    global GONE
    GONE=np.zeros(m.shape,bool); return np.maximum(s,0),np.where(sea,np.clip(.5+s*.5,0,.499),np.maximum(np.clip(.5+s*.5,0,1),.75))
def quads(h,g,x,y):
    """blocks of one square: h 4 m cells (0 none), g ground under them, with one cell more all round"""
    M=Mesh(); done=np.zeros((256,256),bool); c=h[1:-1,1:-1]; P=bytes((0,5,0,0)); bx,by=x*SIDE,y*SIDE
    def q(a,n):
        o=len(M.points); M.points+=a; M.facings+=[n]*4; M.paints+=[P]*4; M.triangles+=[(o,o+1,o+2),(o,o+2,o+3)]
    for j in range(256):
        for i in np.flatnonzero((c[j]>0)&~done[j]):
            if done[j,i]: continue
            v=c[j,i]; w=1
            while i+w<256 and c[j,i+w]==v and not done[j,i+w]: w+=1
            d=1
            while j+d<256 and (c[j+d,i:i+w]==v).all() and not done[j+d,i:i+w].any(): d+=1
            done[j:j+d,i:i+w]=1; a,b,e,f=bx+4.*i,by+4.*j,bx+4.*(i+w),by+4.*(j+d); q([(a,b,v),(e,b,v),(e,f,v),(a,f,v)],(0.,0.,1.))
    for dx,dy in ((1,0),(-1,0),(0,1),(0,-1)):  # walls, joined along their run
        nb=h[1+dy:257+dy,1+dx:257+dx]; need=c>nb; lo=np.where(nb>0,nb,g[1:-1,1:-1]-3)
        A,B,C=(need,c,lo) if dy else (need.T,c.T,lo.T)
        for r in range(256):
            i=0; row=np.flatnonzero(A[r])
            for i0 in row:
                if i0<i: continue
                i=i0+1
                while i<256 and A[r,i] and B[r,i]==B[r,i0] and abs(C[r,i]-C[r,i0])<2: i+=1
                t,u=float(B[r,i0]),float(C[r,i0])
                if dy: k=by+4.*(r+(dy>0)); a,b=(bx+4.*i0,k),(bx+4.*i,k); a,b=(b,a) if dy>0 else (a,b)
                else: k=bx+4.*(r+(dx>0)); a,b=(k,by+4.*i0),(k,by+4.*i); a,b=(a,b) if dx>0 else (b,a)
                q([(*a,u),(*b,u),(*b,t),(*a,t)],(float(dx),float(dy),0.))
    return M
def stored(f):
    """all layers of one of the game's own road squares, as meshes to draw again"""
    q=mapart.Pieces(open(f,'rb').read()); D={}
    for m in q.models():
        M=Mesh(); D[m.name.replace('maptile_3d01_','').replace('_std','')]=M
        for p in m.parts:
            o=len(M.points); G=q.graphics; b=p.data(q,p.points_at)[0]; M.points+=q.points(p)
            at,st,_=p.lists[4]
            for i in range(p.count):
                v=mapart.U('<I',G,b+at+st*i)[0]; u,w=(v&1023)/511.5-1,(v>>10&1023)/511.5-1; z=1-abs(u)-abs(w)
                if z<0: u,w=(1-abs(w))*(1 if u>=0 else -1),(1-abs(u))*(1 if w>=0 else -1)
                M.facings.append((u,w,z))
            at,st,_=p.lists[25]; M.paints+=[bytes(G[b+at+st*i:b+at+st*i+4]) for i in range(p.count)]
            M.triangles+=[tuple(o+k for k in t) for t in q.triangles(p)]
    return D
def one(a):
    x,y,masks,hs,bh,bg,R,out,stock=a; O=dict(moulds_()); made=[]
    L=mapart._land(x,y,masks,hs) if masks else collections.defaultdict(Mesh)
    n=name(x,y,'3d01_routes_std'); own=f'leo_br/{n}.#dd'
    if n in stock:
        if not os.path.exists(own): raise SystemExit('fetch first: '+n)
        O['routes']=open(own,'rb').read(); before=stored(own); L.update(before)
        E=collections.defaultdict(Mesh); mapart._bands(x,y,R,E)
        for k,e in E.items():
            M=L[k]; o=len(M.points); M.points+=e.points; M.facings+=e.facings; M.paints+=e.paints; M.triangles+=[tuple(o+i for i in t) for t in e.triangles]
        b=make(O['routes'],x,y,{k:v for k,v in L.items()}); open(os.path.join(out,'replace',n+'.zdd'),'wb').write(b)
        return [(n,len(b),sum(len(v.triangles) for v in L.values()))]
    mapart._bands(x,y,R,L); L['water']=mapart._sea(x,y)
    if bh is not None: L['buildings']=quads(bh,bg,x,y)
    for w,k,ls in (('3d01_water_std','water',('water','water_shallows')),('3d01_terrain_std','terrain',('terrain',)),('3d01_routes_std','routes',tuple(mapart.RISE)),('3d01_buildings_std','buildings',('buildings',))):
        if any(L[n].triangles for n in ls if n!='water'):
            n=name(x,y,w); f=os.path.join(out,'replace' if n in stock else 'new',n+'.zdd')
            try: b=make(O[k],x,y,{n_:L[n_] for n_ in ls})
            except ValueError as e: made.append((n,'TOO BIG',len(L[ls[0]].points))); continue
            open(f,'wb').write(b); made.append((n,len(b),sum(len(L[n_].triangles) for n_ in ls)))
    return made
_m=None
def moulds_():
    global _m
    _m=_m or moulds(); return _m
LAND='../rest/land_all.npz'
NAT=np.array([(m['kind'] in ('grass','sand','soil','gravel','asphalt')) or bool(m.get('ground')) for m in json.load(open('../rest/match_own.json'))['table']])
if __name__=='__main__':
    t=time.time(); out=sys.argv[1]; [os.makedirs(f'{out}/{d}',exist_ok=True) for d in ('new','replace')]
    q=np.load(LAND); print({k:(q[k].shape,q[k].ravel()[:2]) for k in q})
    ZX,ZY=float(q['x0'])-SH[0],float(q['y0'])-SH[1]
    h,m=ground(); h,m=city(h,m)
    land=m>.5; d=grow(land,24); slope=np.hypot(*np.gradient(h,8)); near=grow(~land,8)
    soft=lambda v:np.clip(127.5+v,0,255).astype(np.uint8)
    B=[soft((m-.5)*255)]+[soft((r-d)*40) for r in (6,12,20)]+[soft((3.0-h)*30-near*12),soft((slope-.32)*400)]
    print('ground %.0f s'%(time.time()-t)); fs=[f for f in glob.glob('../cxtmp4/cells/*.npz') if not re.search(r'fwy|_rd|road|brid|sc1_br',f)]+[f for f in glob.glob('../rest/out/tmp/cells/*.npz') if not re.search(r'fwy|_rd|road|brid|rail|tun|__p_',os.path.basename(f))]
    W,H=(X1-X0)*256,(Y1-Y0)*256; top=np.full(W*H,-99,np.float32); q=np.load(LAND)['z'].shape; lim=(ZX+SH[0],ZY+SH[1],ZX+SH[0]+q[1],ZY+SH[1]+q[0]); print('finished land',lim)
    with ProcessPoolExecutor(8) as ex:
        for c,v in ex.map(raster,fs,chunksize=16): top[c]=np.maximum(top[c],v)
        top=top.reshape(H,W); g=lift(h[128:-128,128:-128],(H,W),Image.BILINEAR); sl=lift(slope[128:-128,128:-128],(H,W),Image.BILINEAR); b=np.where((top-g>5+12*np.clip(sl-.25,0,2))&(top-g<330)&(sl<1.1),top,0)
        if not WHOLE: q=np.zeros_like(b); i=[int(v//4) for v in (lim[1]-Y0*SIDE,lim[3]-Y0*SIDE,lim[0]-X0*SIDE,lim[2]-X0*SIDE)]; q[i[0]:i[1],i[2]:i[3]]=b[i[0]:i[1],i[2]:i[3]]; b=q
        q=np.pad(b,1); n=sum((q[1+a:H+1+a,1+e:W+1+e]>0).astype(int) for a in (-1,0,1) for e in (-1,0,1)); b=np.where(n>=5,b,0)
        q=np.pad(b,1); s=np.sort(np.stack([q[1+a:H+1+a,1+e:W+1+e] for a in (-1,0,1) for e in (-1,0,1)]),0)[4]; b=np.where((b>0)&(s>0),np.ceil(np.maximum(s,g+5)/5)*5,0)
        print('blocks %.0f s'%(time.time()-t),(b>0).sum(),b.max()); b=np.pad(b,1); g=np.pad(g,1,'edge')
        void=lambda p: (lambda j,i: 0<=j<GONE.shape[0] and 0<=i<GONE.shape[1] and GONE[j,i] and d[j,i]>6)(int((p[1]-(Y0-1)*SIDE)//8),int((p[0]-(X0-1)*SIDE)//8))
        P=pickle.load(open('../g5paths.pkl','rb')); V=np.array([[float(v) for v in q[:3]] for q in P['vnod']])+[*NEW,0]; R=[]
        for l in P['link']:
            i,j,a_,b_=int(l[0]),int(l[1]),int(l[3]),int(l[4]); n=a_+b_
            if math.dist(V[i],V[j])>400 or P['vnod'][i][4].strip()=='1': continue
            if not WHOLE and not all(lim[0]+56<v[0]<lim[2]-56 and lim[1]+56<v[1]<lim[3]-56 for v in (V[i],V[j])): continue
            si,sj=P['vnod'][i],P['vnod'][j]
            if any(int(q[7]) in (10,14,17,18,19) for q in (si,sj)): continue     # crossings and parking places
            if not WHOLE and max(void(V[i]),void(V[j]),void((V[i]+V[j])/2)): continue
            lay=('routes_aplus',mapart.HIGHWAY,8.) if all(int(q[10])==1 and int(q[6])>=1 for q in (si,sj)) else ('routes_ab',mapart.ROAD,6.5) if n>1 else ('routes_cd',mapart.PATH,3.5)
            R.append((*lay,[tuple(V[i]),tuple(V[j])]))
        by=collections.defaultdict(list)
        for r in R: by[math.floor(r[3][0][0]/SIDE),math.floor(r[3][0][1]/SIDE)].append(r)
        z=np.load('../bridge/route.npz'); over=set()
        for k,wk in (('out','wo'),('back','wb')):   # the bridge: both roadways down their middle
            p,w=z[k],z[wk]; d=np.gradient(p[:,:2],axis=0); d/=np.linalg.norm(d,axis=1)[:,None]; p=p.copy(); p[:,0]+=d[:,1]*w/2; p[:,1]-=d[:,0]*w/2
            s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p[:,:2],axis=0),axis=1))]; q=[tuple(float(np.interp(v,s,p[:,i])) for i in range(3)) for v in np.linspace(0,s[-1],int(s[-1]/16)+2)]
            for c in {(math.floor(a[0]/SIDE),math.floor(a[1]/SIDE)) for a in q}: by[c].append(('routes_aplus',mapart.HIGHWAY,5.5,q)); over.add(c)
        print('the bridge crosses',sorted(name(*c,'')[8:14] for c in over))
        stock=set(re.findall(r'(minimap_\S+?)\.#dd',open('ls2.txt').read())); own={s[:14] for s in stock if 'terrain' in s or 'routes' in s}; J=[]
        for x in range(X0,X1):
            for y in range(Y0,Y1):
                a,c=(y-Y0+1)*128-8,(x-X0+1)*128-8; k=[z[a:a+145,c:c+145] for z in B]
                if (not (k[3]>127).any() or name(x,y,'')[:14] in own) and (x,y) in over: J.append((x,y,None,None,None,None,[r for r in by[x,y] if len(r[3])>2],out,stock)); continue
                if not (k[3]>127).any() or name(x,y,'')[:14] in own:
                    if (k[0]>127).any() and (k[3]>127).any(): print('shared with Leonida',x,y,int((k[0]>127).sum()))
                    continue
                bb,cc=(y-Y0)*256,(x-X0)*256; bh=b[bb:bb+258,cc:cc+258]
                J.append((x,y,b''.join(z.tobytes() for z in k),[float(v) for v in h[a:a+145:4,c:c+145:4].ravel()],bh if bh.any() else None,g[bb:bb+258,cc:cc+258],by[x,y],out,stock))
        M=[r for q in ex.map(one,J) for r in q]
    print(len(J),'squares',len(M),'files %.1f MB'%(sum(r[1] for r in M if r[1]!='TOO BIG')/1e6),'too big:',[r for r in M if r[1]=='TOO BIG'],'biggest',max(M,key=lambda r:r[2]),'%.0f s'%(time.time()-t))
    np.savez_compressed(out+'/look.npz',h=h,m=m,b=b[1:-1,1:-1])

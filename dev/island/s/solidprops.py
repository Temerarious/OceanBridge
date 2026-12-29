"""the solid shapes of all props in the 77 cells, read in full -> gnd/newsolid/<cell>__props.npy (world)"""
import sys; sys.path[:0]=['isle/s','area/s','gnd']; import boxes
import json,glob,os,subprocess,time,collections,numpy as np,shape2; from concurrent.futures import ThreadPoolExecutor; import psolid as S
from concurrent.futures import ProcessPoolExecutor
OFF=np.array([-10850,9090,0]); V=.5; key=lambda g:(g[:,0]+60000)*(1<<34)+(g[:,1]+60000)*(1<<14)+(g[:,2]+2000)
def start(): 
    global H,Jn; import pickle; H,Jn=pickle.load(open('isle/shapes.pkl','rb'))
def one(c):
    import open_ground as O; x,y=c; lo,hi=np.array([x,y])*254-12.,np.array([x+1,y+1])*254+12.; T=[]; there=put=0; D=None
    for s,p,new in Jn.get(c,()):
        t=((H[s]*[p[7],p[7],p[8]])@S.turn(p[3:7]).T+np.array(p[:3]))+OFF
        if new:
            if D is None:
                D=[np.zeros(0,np.int64)]
                for a in (-1,0,1):
                    for b in (-1,0,1):
                        for f in glob.glob(f'isle/all/pre/tmp/solid/{x+a}_{y+b}__*.npy'):
                            if '__props' in f: continue
                            u=np.load(f).astype(float); u=u[(u[...,:2].max(1)>lo).all(1)&(u[...,:2].min(1)<hi).all(1)]
                            if len(u): r,_=O.samples(u,.5); D.append(np.unique(key(np.floor(r/V).astype(np.int64))))
                D=np.unique(np.concatenate(D))
            q=t.mean(1); g=np.floor(q/V).astype(np.int64); hit=np.zeros(len(g),bool)
            for d in np.ndindex(3,3,3):
                if not len(D): break
                kk=key(g+np.array(d)-1); j=np.searchsorted(D,kk).clip(0,len(D)-1); hit|=D[j]==kk
            if hit.mean()>.8: there+=1; continue
            put+=1
        T.append(t)
    if not T: return there,put,np.zeros((0,3,3)),np.zeros((0,2),int)
    T=np.concatenate(T); a=np.linalg.norm(np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]),axis=1); T=T[a>1e-5]; return there,put,T,np.floor(T.mean(1)[:,:2]/254).astype(int)
if __name__=='__main__':
    t0=time.time(); G='D:/Games/Grand Theft Auto V Legacy'; IN=lambda p:boxes.at(p,boxes.WIDE)
    J={}
    for f in glob.glob('rest/work/blocks_p_*.json')+['isle/w2/blocks_new.json']:
        for v in json.load(open(f)).values():
            for s,a,p in v:
                q=[x for x in p if IN(x)]
                if q: J.setdefault(s,[a,[]])[1].extend(q)
    def fn(s): return f'gnd/rawp/{s}{J[s][0][-4:]}'
    for n in (40,8,1):
        need=[J[s][0] for s in J if not os.path.exists(fn(s))]; B=[need[i:i+n] for i in range(0,len(need),n)]
        with ThreadPoolExecutor(6) as th: list(th.map(lambda b:subprocess.run([S.X,'--game',G,'extract',*b,'-o','gnd/rawp'],capture_output=True,stdin=subprocess.DEVNULL),B))
    print('kinds',len(J),'missing',[s for s in J if not os.path.exists(fn(s))][:9],round(time.time()-t0),'s',flush=True)
    R=json.load(open('rest/size.json')); info=json.load(open('isle/w2/info.json')); H={}; c=collections.Counter(); box=[]; far=[]
    for s in J:
        if not os.path.exists(fn(s)): continue
        try:
            t=shape2.shape(fn(s)); S.bound=shape2.old; o=S.shape(fn(s))
        except Exception as e: c['bad '+str(e)[:40]]+=1; continue
        finally: S.bound=shape2.bound
        if t is None or not len(t): c['no shape']+=1; continue
        b=info[s][1] if s in info else R[s][4] if s in R else None
        if b:
            q=t.reshape(-1,3); lo,hi=np.array(b[:3]),np.array(b[3:])
            if (q.min(0)<lo-1.5).any() or (q.max(0)>hi+1.5).any(): far.append(s); continue
        H[s]=t; c['shape']+=1
        if o is not None and len(o)<len(t)-0 : box.append((s,len(o),len(t),len(J[s][1])))
    print(c,'do not fit',len(far),far[:8]); print('were a coarse box',len(box),'kinds',sum(b[3] for b in box),'places',sorted(box,key=lambda b:-b[3])[:25]); print('heavy',sorted(((len(H[s])*len(J[s][1]),s,len(H[s])) for s in H),reverse=True)[:12])
    def slim(t):
        """fewer corners for shapes of many triangles: corners within a grid step become one"""
        if len(t)<=500: return t
        for g in (.08,.15,.25,.4,.6,.9):
            v=t.reshape(-1,3); q=np.floor(v/g).astype(int); _,i=np.unique(q,axis=0,return_inverse=True); i=i.ravel(); n=np.bincount(i); m=np.stack([np.bincount(i,v[:,k])/n for k in range(3)],1); f=i.reshape(-1,3); f=f[(f[:,0]!=f[:,1])&(f[:,1]!=f[:,2])&(f[:,0]!=f[:,2])]; _,u=np.unique(np.sort(f,1),axis=0,return_index=True); o=m[f[u]]
            if len(o)<=500: return o
        return o
    H={s:slim(t) for s,t in H.items()}; newk={l[0] for v in json.load(open('isle/w2/blocks_new.json')).values() for l in v}; Jn={}; import pickle
    for s in H:
        for x in J[s][1]: Jn.setdefault((int((x[0]-10850)//254),int((x[1]+9090)//254)),[]).append((s,x,s in newk))
    pickle.dump((H,Jn),open('isle/shapes.pkl','wb')); os.makedirs('isle/all/newsolid',exist_ok=True); [os.remove(f) for f in glob.glob('isle/all/newsolid/*')]; print('blocks with props',len(Jn),round(time.time()-t0),'s',flush=True); B={}; n=there=put=old=0
    with ProcessPoolExecutor(6,initializer=start) as ex:
        for a,b,T,k in ex.map(one,sorted(Jn),chunksize=2):
            there+=a; put+=b; n+=len(T)
            for c in {tuple(v) for v in k.tolist()}:
                if c in boxes.ALL: B.setdefault(c,[]).append(T[(k==c).all(1)].astype('f8'))
    for x,y in boxes.ALL:
        if (x,y) in B: np.save(f'isle/all/newsolid/{x}_{y}__props.npy',np.concatenate(B[x,y]))
        f=f'isle/all/pre/tmp/solid/{x}_{y}__props.npy'; old+=len(np.load(f)) if os.path.exists(f) else 0
    print('new objects whose shape was there already',there,'added',put,'prop triangles',old,'->',n,round(time.time()-t0),'s SOLIDDONE')

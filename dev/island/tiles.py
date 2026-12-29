"""tiles.py: the island's ground as 256 m tiles in GTA VI paints (the desert keeps its own), far tiles over them -> isle/landout"""
import sys,os,json,struct,time,shutil,numpy as np; from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,'@TOOLS@'); import ls_land_all as A; LL=A.LL
SP=os.getcwd(); DES=(-10874,11434,-8314,12970); X,Y=-14474,5274
RUN='@GAME_MODS@'; V='@REF@/'
def init(land,tmp,out):
    global MK,PA
    LL.setup(dict(atlas=SP+'/atlas/builder',mould=SP+'/atlas/mould_street',land=land,tmp=tmp,out=out)); import pieces
    MK=dict(street=LL.MK,desert=pieces.Maker(SP+'/gnd/mould_desert2',-30.0),town=pieces.Maker(SP+'/area/mould',-30.0)); q=np.load('gnd/out4/tmp/paint.npz'); PA=dict(desert=(q['W'],int(q['X']),int(q['Y'])),town=(np.load('isle/all/out4/tmp/paint_w.npy',mmap_mode='r'),X,Y))
def tile(j):
    name,x,y,wide,hard,drop,look=j; e=16; z,W=LL.part(x,y,wide,e,not hard); n=wide+2*e+1; w=W
    if look!='street':
        P,PX,PY=PA[look]; r=np.clip(np.arange(y-e,y+wide+e+1)-PY,0,P.shape[0]-1); c=np.clip(np.arange(x-e,x+wide+e+1)-PX,0,P.shape[1]-1); w=np.ascontiguousarray(P[r[0]:r[-1]+1,c[0]:c[-1]+1][np.ix_(r-r[0],c-c[0])]); W=np.zeros_like(w); W[...,3]=255; W[...,0][w[...,0].astype(int)+(0 if look=='desert' else w[...,1])>127]=255; W=np.ascontiguousarray(W)
    LL.MK=MK[look]; zz=np.ascontiguousarray(z-drop,'<f4'); S,G=LL.MK.body(name,'slod2',x,y,wide,wide,(zz.ctypes.data,w.ctypes.data,n,n,x-e,y-e)); S=bytearray(S)
    if hard:
        t=os.path.join(LL.A['tmp'],str(os.getpid())); os.makedirs(t,exist_ok=True)
        try: so=bytearray(A.solid(z,W,wide,e,t))
        except ValueError as x_: return name,float(z.max())
        LL.embed(S,so); S[struct.unpack_from('<Q',S,8)[0]-A.S0+8]=1 if len(S)<=65536 else 2
    d=LL.MK.file([(name,(S,G))],True); open(f'{LL.A["out"]}/stream/{name}.zdr','wb').write(d); return name,x+wide/2,y+wide/2,struct.unpack_from('<3f',S,0x30),struct.unpack_from('<3f',S,0x40),len(d),hard,look
if __name__=='__main__':
    sys.path[:0]=['isle/s','area/s','gnd']; import open_ground as O; t0=time.time(); out,tmp='isle/landout','isle/landtmp'; shutil.rmtree(out,ignore_errors=True); os.makedirs(out+'/stream'); os.makedirs(tmp,exist_ok=True); land='isle/land.npz'
    q=np.load('isle/all/land_test2.npz'); z=q['z'].astype('f4'); x0,y0=int(q['x0']),int(q['y0']); np.savez(land,z=z,kind=q['kind'],x0=x0,y0=y0); L=z
    for ax in (0,1):                                # lowest ground within 16 m, for the far tiles
        for s in (1,2,4,8,1):
            p=np.pad(L,[(s,s) if k==ax else (0,0) for k in (0,1)],'edge'); n=L.shape[ax]; a=[slice(None)]*2; b=a.copy(); a[ax]=slice(0,n); b[ax]=slice(2*s,n+2*s); L=np.minimum(L,np.minimum(p[tuple(a)],p[tuple(b)]))
    np.save(tmp+'/low.npy',L); del L,p,z
    OWN,_,_=O.regions(X,Y,7969,11553); import boxes; C=np.zeros_like(OWN); g=lambda S:np.array([[(x,y) in S for x in range(-70,10)] for y in range(10,80)]); cy=np.floor((np.arange(OWN.shape[0])+Y)/254).astype(int)-10; cx=np.floor((np.arange(OWN.shape[1])+X)/254).astype(int)+70
    P=json.load(open(RUN+'/plugins/gta6-ocean-bridge/addons/10_ls_city.json'))['props']; city={(int(q[1].replace('m','-')),-int(q[2].replace('m','-'))) for q in (p['name'].split('_') for p in P)}; C=g(city-boxes.ALL)[np.ix_(cy,cx)]; OWN=g(boxes.REST)[np.ix_(cy,cx)]
    part=lambda M,x,y,w:int(M[max(0,y-Y):max(0,y-Y+w),max(0,x-X):max(0,x-X+w)].sum())
    def look(x,y,w): return 'desert' if x>=DES[0] and y>=DES[1] and x+w<=DES[2] and y+w<=DES[3] else 'town' if part(OWN,x,y,w)>part(C,x,y,w) else 'street'
    R=json.load(open(RUN+'/plugins/gta6-ocean-bridge/addons/00_ls_land.json')); wide=dict(n=256,d=256,g=512,f=512,h=1024); gone=[]; jobs=[]; nm=lambda c,x,y:f'lsland_{c}{(x-A.AX)//256:02d}_{-((y-A.AY)//256):02d}'.replace('-','m')
    for p in R['props']:
        c=p['name'][7]; w=wide[c]; x,y=round(p['x']-w/2),round(p['y']-w/2)
        if not part(OWN,x,y,w): continue
        gone.append(p['name']); s=256 if c in 'ndg' else 512
        for i in range(0,w,s):
            for k in range(0,w,s): jobs.append((nm('d' if s==256 else 'f',x+i,y+k),x+i,y+k,s,s==256,0.0 if s==256 else 1.0,look(x+i,y+k,s)))
    assert len({j[0] for j in jobs})==len(jobs)
    with ProcessPoolExecutor(5,initializer=init,initargs=(land,tmp,out)) as ex: made=list(ex.map(tile,jobs,chunksize=2))
    none=[r for r in made if len(r)==2]; made=[r for r in made if len(r)>2]; print('quarters with no solid ground (deep sea)',len(none),'highest',max([r[1] for r in none] or [0])); assert all(r[1]<-8 for r in none)
    sys.path.insert(0,V+'ref/VISE/scripts/stream-prop'); import convert_ls_rage9 as CV,map_types,rhash
    box={}
    for p in R['props']: b_=open(f'{RUN}/mods/stream/addon/lsland/{p["name"]}.zdr','rb').read(96); box[p['name']]=struct.unpack_from('<3f',b_,16+0x30),struct.unpack_from('<3f',b_,16+0x40)
    G=set(gone); keep=[p for p in R['props'] if p['name'] not in G]; assert not {r[0] for r in made}&{p['name'] for p in keep}
    new=[dict(name=r[0],visual_hash64=f'0x{rhash.mm3_64(r[0]):016X}',collision_hash64='0x0000000000000000',x=r[1],y=r[2],z=0.0,stream=600.0 if r[6] else 7000.0,solid=int(r[6]),rx=0.0,ry=0.0,rz=0.0) for r in made]; box.update({r[0]:(r[3],r[4]) for r in made}); R['props']=keep+new
    open(out+'/stream/ls_land.ztyp','wb').write(CV.archetypes(map_types,open(V+'survey/gtav/vespucci/pilot_vb01/donor/am_electronics.#typ','rb').read(),'prop_am_camera_action_01a',[(p['name'],*box[p['name']],LL.TRY[0]) for p in R['props']],6000.0)); json.dump(R,open(out+'/00_ls_land.json','w'),indent=1); json.dump(gone,open(out+'/gone.json','w'))
    import collections; print(round(time.time()-t0),'s',len(gone),'old tiles give way to',len(made),collections.Counter((r[7],r[6]) for r in made),round(sum(r[5] for r in made)/1e6),'MB; list',len(R['props']))

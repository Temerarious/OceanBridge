"""gen.py: the town scripts for the whole island outside the city, as one piece -> isle/s"""
import re
A='isle/all'; X,Y,W,H=-14474,5274,7969,11553
def go(n,*r):
    s=open(f'area/paleto/s/{n}').read(); s=s.replace("['area/paleto/s','area/s','gnd']","['isle/s','area/s','gnd']").replace('area/paleto/',A+'/').replace('X,Y,W,H=-11402,14490,1057,1569',f'X,Y,W,H={X},{Y},{W},{H}').replace('X,Y=-11402,14490',f'X,Y={X},{Y}')
    for a in ('match.json','hashnames.json','roadmap.json','layids.json','newk.npy'): s=s.replace('area/'+a,'isle/'+a)
    for a,c in r: assert s.count(a)==1,(n,a,s.count(a)); s=s.replace(a,c)
    assert not re.search(r'1140\d|14490|paleto',s),(n,re.findall(r'.{40}(?:1140\d|14490|paleto).{20}',s)); open(f'isle/s/{n}','w').write(s)
go('roads.py',("    P,N,K=[],[],[]; t,u,w=p.astype(float),n.astype(float),k\n","    if not len(k): return p.astype(float),n.astype(float),k   # if not len(w): return p\n    P,N,K=[],[],[]; t,u,w=p.astype(float),n.astype(float),k\n")); go('press.py'); go('lift.py'); go('dropghost.py'); go('ghost4.py',("h=s[:,2]-ground(s); up=(h>.3);","h=s[:,2]-ground(s); al=np.bincount(np.unique(k,return_inverse=True)[1].ravel()[i],minlength=len(np.unique(k))); up=(h>.3);"),("bad=(n>=4)&","bad=(n>=4)&(n>=.6*al)&"),("if hb.min()>2.2: continue","if hb.min()>2.2 or (H[0]-L[0])*(H[1]-L[1])>1500: continue")); go('underpaint.py')
go('holes4.py',("ZN=np.load('isle/all/out4/tmp/check.npz')['zn']","ZN=np.load('isle/all/out4/tmp/check.npz')['zn']"))
go('recolour.py',("[...,:3].astype(int)","[...,:3].astype(np.int16)"))
go('open_ground.py',
 ("sys.path.insert(0,'area/s'); import town;","sys.path.insert(0,'isle/s'); import town; assert town.__file__.replace(chr(92),'/').endswith('isle/s/town.py'),town.__file__;"),
 ("Q=np.where(ib,NEWK[Q%MASKED]+(Q//MASKED)*MASKED,Q).astype(k.dtype)","r_=np.cross(P[:,1]-P[:,0],P[:,2]-P[:,0]); hold=RIDGE[Q%MASKED]&(np.abs(r_[:,2])<.80*np.linalg.norm(r_,axis=1)); Q=np.where(ib&~hold,NEWK[Q%MASKED]+(Q//MASKED)*MASKED,Q).astype(k.dtype)"),
 ("NEWK=np.load(os.environ['GND_NEWK']) if os.environ.get('GND_NEWK') else None;","global EA,RIDGE; RIDGE=np.load('isle/ridge.npy') if a[7] else None; NEWK=np.load(os.environ['GND_NEWK']) if os.environ.get('GND_NEWK') else None; EA=np.load(a[6]+'/earth2.npy',mmap_mode='r') if a[7] else None;"),
 ("E=ext((np.load(os.environ['GND_EARTH'],mmap_mode='r')[...]>0).astype(np.uint8),2,np.maximum);","E=EA;"),
 ("inside=np.zeros((H,W),bool); inside[e+3:-e-3,e+3:-e-3]=True;","OWN,DES,CITY=regions(X,Y,W,H); inside=OWN&~DES; dz=np.load('gnd/land_test2.npz')['z'][cut].astype('f4'); old=np.where(DES,dz,old); np.save(tout+'/earth2.npy',ext((np.load(os.environ['GND_EARTH'])>0).astype(np.uint8),2,np.maximum));"),
 ("new=new.astype('f4')\n","new=np.where(CITY,np.minimum(new,old),new).astype('f4'); free&=~CITY|(new>=want-.02); free|=DES&has&~steep&(np.abs(old-want)<.12)\n    del hi,lw,want,near,lowk,dz\n"),
 ("def halve(t,w):","""def regions(X,Y,W,H):
    \"\"\"per metre: a block that is built here; the finished desert (its land stays); within 12 m of a city block\"\"\"
    sys.path.insert(0,'isle/s'); import boxes as b; C=254; g=lambda S:np.array([[(x,y) in S for x in range(-70,10)] for y in range(10,80)]); cx=np.floor((np.arange(W)+X)/C).astype(int)+70; cy=np.floor((np.arange(H)+Y)/C).astype(int)-10; at=lambda S:g(S)[np.ix_(cy,cx)]
    P=json.load(open('@GAME_MODS@/plugins/gta6-ocean-bridge/addons/10_ls_city.json'))['props']; city={(int(q[1].replace('m','-')),-int(q[2].replace('m','-'))) for q in (p['name'].split('_') for p in P)}
    D=np.zeros((H,W),bool); r=b.R_; D[b.DES[1]+r-Y:b.DES[3]-r-Y+1,b.DES[0]+r-X:b.DES[2]-r-X+1]=True; return at(b.ALL),D,ext(at(city).astype(np.uint8),12,np.maximum)>0
def halve(t,w):"""),
 ("np.savez(tout+'/paint.npz',W=Wt,X=X,Y=Y)","np.savez(tout+'/paint.npz',W=Wt,X=X,Y=Y); np.save(tout+'/paint_w.npy',Wt)"),
)
s=open('isle/bank.py').read()
for a,c in (("sys.path[:0]=['area/s','gnd']","sys.path[:0]=['isle/s','area/s','gnd']"),("(L>.55)","(L>.70)"),("q=np.load(out+'/tmp/paint.npz'); w=q['W'][...,:3].astype('f4')/255; W=np.concatenate([w,1-w.sum(2,keepdims=True)],2); PX,PY=int(q['X']),int(q['Y'])",f"W=np.load(out+'/tmp/paint_w.npy',mmap_mode='r'); PX,PY={X},{Y}"),
 ("P=(W[np.ix_(r0,e0)]*(1-u)*(1-v)+W[np.ix_(r0+1,e0)]*u*(1-v)+W[np.ix_(r0,e0+1)]*(1-u)*v+W[np.ix_(r0+1,e0+1)]*u*v).astype('f4')","a_,b_=r0.min(),e0.min(); w=np.array(W[a_:r0.max()+2,b_:e0.max()+2,:3]).astype('f4')/255; w=np.concatenate([w,1-w.sum(2,keepdims=True)],2); r0=r0-a_; e0=e0-b_; P=(w[np.ix_(r0,e0)]*(1-u)*(1-v)+w[np.ix_(r0+1,e0)]*u*(1-v)+w[np.ix_(r0,e0+1)]*(1-u)*v+w[np.ix_(r0+1,e0+1)]*u*v).astype('f4')")): assert s.count(a)==1,a; s=s.replace(a,c)
open('isle/s/bank.py','w').write(s); print('ok')

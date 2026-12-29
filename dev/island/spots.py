"""test places outside the city: the nearest open road surface with solid ground right under it -> isle/spots.json"""
import sys,glob,re,json,numpy as np; sys.path[:0]=['isle/s','area/s','gnd']; import open_ground as O
W=dict(chiliad=(500,5590),sawmill=(-560,5320),paletoforest=(-780,5400),northcoast=(1500,6430),lighthouse=(3310,5150),eastcoast=(2580,5080),humane=(3480,3680),grapeseed=(1700,4800),alamo=(1960,3830),prison=(1830,2600),quarry=(2680,2800),windfarm=(2160,1900),powerstation=(2720,1520),dam=(1660,-60),vinewoodeast=(1210,650),tongva=(-1540,1370),vineyard=(-1880,2030),zancudo=(-2070,3130),westcoast=(-2550,2320),raton=(-1580,4540),cape=(-2210,4270),chumash=(-3090,1120),route68=(-120,2800),harmony=(560,2690))
m=json.load(open('isle/match.json')); H=json.load(open('isle/hashnames.json')); road=np.zeros(65536,bool); RR=re.compile('road|tarmac|asphalt|highway|freeway'); NO=re.compile('sign|line|mark|edge|decal|rail|prop|crack|stain')
for k,i in m['use'].items():
    n=H.get(k,k).lower()
    if i>=0 and RR.search(n) and not NO.search(n): road[i]=True
out={}
for n,(x,y) in W.items():
    X,Y=x-10850,y+9090; cx,cy=X//254,Y//254; S=[];T=[]
    for a in (-1,0,1):
        for b in (-1,0,1):
            for f in glob.glob(f'isle/all/out4/tmp/cells/{cx+a}_{cy+b}__open.npz'):
                d=np.load(f); p,k=d['p'],d['k'].astype(int); c=p.mean(1); u=road[k]&(np.hypot(c[:,0]-X,c[:,1]-Y)<230); T.append(p[u].astype(float))
            for f in glob.glob(f'isle/all/out4/tmp/solid/{cx+a}_{cy+b}__*.npy'):
                p=np.load(f); c=p.mean(1); S.append(p[np.hypot(c[:,0]-X,c[:,1]-Y)<250].astype(float))
    T=np.concatenate(T) if T else np.zeros((0,3,3)); S=np.concatenate(S) if S else T
    if not len(T): print(n,'no road'); continue
    f=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]); L=np.linalg.norm(f,axis=1); ok=(L>1)&(np.abs(f[:,2])>.95*L); c=T[ok].mean(1); o=np.argsort(np.hypot(c[:,0]-X,c[:,1]-Y))
    for i in o[:200]:
        q=c[i]; u=(S[...,:2].max(1)>q[:2]-.6).all(1)&(S[...,:2].min(1)<q[:2]+.6).all(1); z,_=O.samples(S[u],.2); z=z[np.hypot(z[:,0]-q[0],z[:,1]-q[1])<.4]
        if len(z) and abs(z[:,2]-q[2]).min()<.15 and not ((z[:,2]>q[2]+.3)&(z[:,2]<q[2]+12)).any(): out[n]=[round(float(v),1) for v in q]; break
    print(n,out.get(n,'none found'),flush=True)
json.dump(out,open('isle/spots.json','w'))

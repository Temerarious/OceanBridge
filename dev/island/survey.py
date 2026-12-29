"""flat ground, road and sidewalk materials of the island that no rule covers yet, by area"""
import sys,json,glob,re,numpy as np; sys.path[:0]=['isle/s','area/s','gnd']; import town; from concurrent.futures import ProcessPoolExecutor
def one(f):
    s=np.load(f); p=s['p'].astype(float); k=s['k'].astype(int); g=np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]); a=np.linalg.norm(g,axis=1)/2; ok=np.abs(g[:,2])>1.4*a; uv=s['n'][...,3:].astype(float); e,h=uv[:,1]-uv[:,0],uv[:,2]-uv[:,0]; u=np.abs(e[:,0]*h[:,1]-e[:,1]*h[:,0])/2; b=ok&(k>=30000); return np.bincount(k[ok]%30000,a[ok],15000),np.bincount(k[b]%30000,a[b],15000),np.bincount(k[ok]%30000,u[ok],15000)
if __name__=='__main__':
    K=town.kinds('isle/match.json'); m=json.load(open('isle/match.json')); H=json.load(open('isle/hashnames.json')); nm={}; [nm.setdefault(i,set()).add(H.get(n,n)) for n,i in m['use'].items()]; rm=json.load(open('area/roadmap.json')); done={int(a) for d in rm.values() for a in d}
    with ProcessPoolExecutor(6) as ex: R=list(ex.map(one,glob.glob('isle/all/pre/tmp/cells/*.npz'),chunksize=8))
    A,S,U=(sum(r[i] for r in R) for i in range(3)); np.save('isle/areas.npy',A); print('flat km2',round(A.sum()/1e6,1)); n=lambda i:sorted(nm.get(int(i),['?']))[0][:44]
    for v,t in enumerate(('stays','dry','green','earth','sand')):
        I=[i for i in np.argsort(-A) if i<len(K) and K[i]==v]; print('##',t,round(sum(A[i] for i in I)/1e6,2),'km2',', '.join(f'{n(i)} {round(A[i]/1000)}k' for i in I if v and A[i]>30000))
    print('## neither ground nor known road')
    for i in np.argsort(-A)[:400]:
        if A[i]>2500 and i<len(K) and not K[i] and i not in done: q=m['table'][i]; print(i,n(i),round(A[i]),'soft' if S[i]>.5*A[i] else '','m/tile',round((A[i]/max(U[i],1e-6))**.5,1),q.get('cut') or '',q['kind'],[round(v) for v in q.get('mean',[])])

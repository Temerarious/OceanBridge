import sys; sys.path[:0]=['isle/s','area/s','gnd','@TOOLS@']
import json,os,re,collections,glob,hashlib,numpy as np; import ls_rage9 as L; from concurrent.futures import ProcessPoolExecutor
def one(s):
    try: parts=L.model_parts(f'isle/w2/glb/{s}.glb')
    except Exception as e: return s,str(e)[:80],0,0,None
    R=[(n.lower(),hashlib.sha1(i).hexdigest() if i else None,len(t),float(np.linalg.norm(np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]]),axis=1).sum()/2) if len(t) else 0.) for n,i,p,nr,u,t in parts]; v=np.concatenate([p[t].reshape(-1,3) for n,i,p,nr,u,t in parts if len(t)] or [np.zeros((1,3))]); return s,R,sum(r[2] for r in R),0,[*v.min(0).tolist(),*v.max(0).tolist()]
if __name__=='__main__':
    b=[l for v in json.load(open('isle/w2/blocks_new.json')).values() for l in v]; P=json.load(open('rest/placed.json')); I=json.load(open('gnd/index2.json')); ev=collections.Counter(p[2] for p in P if p[4] in I and __import__('boxes').at(p[5]) and not re.search(r'_(strm|long|critical|interior|occl)?_?\d+$',p[2])); print('odd map files',ev.most_common(60))
    with ProcessPoolExecutor(9) as ex: R=list(ex.map(one,[l[0] for l in b],chunksize=8))
    print('unreadable',[r[:2] for r in R if isinstance(r[1],str)][:10]); json.dump({r[0]:[r[2],r[4],r[1]] for r in R if not isinstance(r[1],str)},open('isle/w2/info.json','w')); n={l[0]:len(l[2]) for l in b}
    print('triangles in all',sum(r[2]*n[r[0]] for r in R if r[2]),'heaviest',[(r[0],r[2],n[r[0]]) for r in sorted(R,key=lambda r:-(r[2] or 0)*n[r[0]])[:25]])
    m=json.load(open('area/match_lines.json'))['use']; need=collections.Counter()
    for r in R:
        if isinstance(r[1],str): continue
        for nme,h,t,a in r[1]:
            k=h or nme
            if k not in m: need[k,'inside' if h else 'by name']+=a*n[r[0]]
    N=json.load(open('rest/texidx.json')); print('pictures already packed cover the rest; new',len(need),collections.Counter(k[1] for k in need)); bn=[k[0] for k in need if k[1]=='by name']; print('found by name',sum(x in N for x in bn),'not',[x for x in bn if x not in N][:40])

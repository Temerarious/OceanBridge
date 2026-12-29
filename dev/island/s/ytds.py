"""index of the picture dictionaries the first round missed, and the pictures the new models ask for by name"""
import sys; sys.path[:0]=['isle/s','area/s','gnd']
import json,re,os,glob,subprocess,hashlib,collections; from concurrent.futures import ThreadPoolExecutor
from names import X,G,ls
I=json.load(open('isle/w2/info.json')); B=[l for v in json.load(open('isle/w2/blocks_new.json')).values() for l in v]; D=set()
todo=[f'{G}/x64h.rpf/levels/gta5/props',f'{G}/x64i.rpf/levels/gta5/props',f'{G}/x64j.rpf/levels/gta5',f'{G}/x64n.rpf/levels/gta5/_hills/cs_xref.rpf',f'{G}/x64n.rpf/levels/gta5/_hills']
with ThreadPoolExecutor(12) as ex:
    for _ in range(4):
        n=[]
        for r in ex.map(ls,todo):
            for k,p in r:
                if p.endswith('.ytd') and '+hi' not in p and not re.search('slod|_lod',p): D.add(p)
                elif k in('dir','rpf') and not re.search('city|dest|interior',p): n.append(p)
        todo=n if len(n)<400 else []
    D=sorted(d.split('Legacy/')[1] for d in D); N={}
    def pics(p): return p,subprocess.run([X,'--game',G,'textures',p],capture_output=True,text=True,errors='replace',stdin=subprocess.DEVNULL).stdout
    for p,o in ex.map(pics,D):
        for l in o.splitlines():
            m=re.match(r'\s*(\S.*?)\s+(\d+)x(\d+)\s',l)
            if m:
                k=m[1].lower(); w,h=int(m[2]),int(m[3])
                if k not in N or w*h>N[k][1]*N[k][2]: N[k]=[p,w,h]
    print(len(D),'dictionaries',len(N),'names'); T=json.load(open('rest/texidx.json')); C5=json.load(open('@TOOLS@/gtav_textures.json'))['names']; use=json.load(open('area/match_lines.json'))['use']; want=collections.defaultdict(set); no=[]; al={}
    def find(k):
        for q in [k]+[k[:i] for i in range(len(k)-3,5,-1)]:
            for t in (N,T,C5):
                if q in t: return q,t[q][0]
            if q==k and not (k.endswith('_a') or len(k)>14): return None
        return None
    for b in B:
        for n,h,t,a in I[b[0]][2]:
            if not h and n not in use:
                f=find(n)
                if f: want[f[1]].add(f[0]); al[n]=f[0]
                else: no.append(n)
    def out(j):
        p,ns=j; d='isle/w2/ytd/'+hashlib.sha1(p.encode()).hexdigest()[:16]; os.makedirs(d,exist_ok=True); subprocess.run([X,'--game',G,'textures',p,'--export',d,'--png'],capture_output=True,stdin=subprocess.DEVNULL)
        for f in os.listdir(d):
            if f[:-4].lower() not in ns: os.remove(f'{d}/{f}')
    list(ex.map(out,want.items()))
json.dump(al,open('isle/w2/alias.json','w')); print('found',len(al),'files',len(glob.glob('isle/w2/ytd/*/*.png')),'without',sorted(set(no))[:40])

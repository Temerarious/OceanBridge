"""pictures of the newly shown objects + the drawn road pictures -> tex/own bins and gnd/match_roads.json"""
import sys; sys.path[:0]=['isle/s','area/s','gnd','@TOOLS@']
import json,io,os,re,glob,hashlib,collections,copy,numpy as np; import ls_own as W,ls_rage9 as L,ls_match as M; from PIL import Image; from concurrent.futures import ProcessPoolExecutor
R='@REF@/ref/VISE/scripts'; PK='@GAME@/data/ttdb/props/ttdb_props_0_3.ttpf'
def conv(j):
    k,src,cut=j; W.CUTS={k} if cut else set()
    if glob.glob(f'tex/own/{"a_" if cut else ""}{k}.*.bin'): return ''
    try: W.convert(k,io.BytesIO(src) if isinstance(src,bytes) else src,1024 if k.startswith('r6_') else 512); return ''
    except Exception as e: return f'{k} {e}'
if __name__=='__main__':
    info=json.load(open('isle/w2/info.json')); al=json.load(open('isle/w2/alias.json')); m=json.load(open('area/match_lines.json')); F={os.path.basename(f)[:-4].lower():f for f in glob.glob('isle/w2/ytd/*/*.png')}; n0=len(m['table']); use=m['use']; J=[]; cls={}; names={}; cnt=collections.Counter()
    for s in info:
        for name,img,p,nr,uv,t in L.model_parts(f'isle/w2/glb/{s}.glb'):
            n=name.lower(); k=hashlib.sha1(img).hexdigest() if img else n
            if k in use or k in cls or not len(t): continue
            src=img or F.get(al.get(n,'')); 
            if not src: cls[k]=-1; cnt['no picture']+=1; continue
            a=np.asarray(Image.open(io.BytesIO(src) if isinstance(src,bytes) else src).convert('RGBA'))[...,3]; lo=(a<40).mean(); mid=((a>=40)&(a<215)).mean()
            if re.search('decal|_dec_|shadow|splat|stain|grime|glow|emissive|corona|scuff',n) : c=-1
            elif lo>=.08 and mid<.4: c='cut'
            elif lo>=.05 or mid>.5 and a.max()<250: c=-1
            else: c='solid'
            cls[k]=c; names[k]=n or s; cnt[c]+=1
            if c!=-1: J.append((k,src,c=='cut'))
    road=[]; J+=[('r6_'+os.path.basename(f)[:-4],f,False) for f in road]
    with ProcessPoolExecutor(8,initializer=W.start,initargs=('area/w2','tex/own',R,PK,set(),set())) as ex: bad=[b for b in ex.map(conv,J,chunksize=8) if b]
    print(cnt,len(J),'pictures',len(bad),'failed',bad[:4]); badk={b.split()[0] for b in bad}
    keys=json.load(open('area/own_keys.json')); import ls_pool as Q; tt=Q.tools(R); last=[tt.read_pool_directory(PK.replace('props_0_3',f'props_{i}_3'))['keys'][-1] for i in range(4)]; taken={v for p in keys.values() for v in p}
    def own(k):
        if k in keys: return keys[k]
        i=int(hashlib.sha1(k.encode()).hexdigest(),16)%4
        for salt in range(100):
            h=hashlib.blake2b(f'{k}/{salt}'.encode(),digest_size=16).digest(); key=last[i]+4+int.from_bytes(h[:8],'little')%(2**64-1024-last[i]); key=(key&~3)|i; name=int.from_bytes(h[8:12],'little')
            if key>last[i] and key not in taken and name not in taken and name>0xFFFF: break
        taken.update((key,name)); keys[k]=[key,name]; return keys[k]
    T={}
    for t in m['table']:
        if t.get('own') and not t.get('cut') and not t.get('raise') and not t.get('ground'): T.setdefault(t['kind'],t)
    fence=next(t for t in m['table'] if t.get('cut')=='cut'); mean={os.path.basename(f).split('.')[0]:[int(v) for v in os.path.basename(f).split('.')[3:6]] for f in glob.glob('tex/own/*.bin')}; kc=collections.Counter()
    for k,c in cls.items():
        if c==-1 or k in badk: use[k]=-1; continue
        kind=next((v for w,v in M.NAME if re.search(w,names[k])),'concrete'); kind=kind if kind in T and kind!='glass' else 'concrete'; kc[c if c=='cut' else kind]+=1; q='a_'+k if c=='cut' else k; use[k]=len(m['table']); m['table'].append(dict(copy.deepcopy(fence if c=='cut' else T[kind]),dif=own(q),mean=mean[q],own=True))
    for k,_,_ in J:
        if k.startswith('r6_'): own(k)
    assert all(keys[k]==v for k,v in json.load(open('area/own_keys.json')).items()); json.dump(keys,open('isle/own_keys.json','w')); json.dump({k:mean[k] for k in keys if k.startswith('r6_')},open('isle/r6mean.json','w')); json.dump(m,open('isle/match.json','w')); print(kc,'table',n0,'->',len(m['table']),'keys',len(keys))

"""the island's road materials -> isle/match.json (rows only added), isle/roadmap.json, isle/newk.npy, isle/ridge.npy, keys"""
import sys,json,copy,re,os,glob,hashlib,numpy as np; sys.path[:0]=['isle/s','area/s','gnd','@TOOLS@']
import town,newmat as M,ls_own as W,ls_pool as Q; from concurrent.futures import ProcessPoolExecutor
if __name__=='__main__':
    if not os.path.exists('isle/match_props.json'): os.replace('isle/match.json','isle/match_props.json'); os.replace('isle/own_keys.json','isle/own_keys_props.json')
    m=json.load(open('isle/match_props.json')); tab=m['table']; n0=len(tab); keys=json.load(open('isle/own_keys_props.json')); k0=dict(keys); D=json.load(open('isle/drawn.json')); H=json.load(open('isle/hashnames.json')); rm=json.load(open('area/roadmap.json')); done={int(a) for d in rm.values() for a in d}
    K={n:'r6_is_'+n for n in D}; [os.remove(f) for k in K.values() for f in glob.glob(f'tex/own/{k}.*.bin')]
    with ProcessPoolExecutor(6,initializer=W.start,initargs=('isle/w2','tex/own',M.R,M.PK,set(),set())) as ex: bad=[x for x in ex.map(M.conv,[(K[n],f'isle/drawn/tw_{n}.png',False) for n in D]) if x]
    assert not bad,bad; tt=Q.tools(M.R); last=[tt.read_pool_directory(M.PK.replace('props_0_3',f'props_{i}_3'))['keys'][-1] for i in range(4)]; taken={v for p in keys.values() for v in p}
    for k in K.values():
        i=int(hashlib.sha1(k.encode()).hexdigest(),16)%4
        for salt in range(100):
            h=hashlib.blake2b(f'{k}/{salt}'.encode(),digest_size=16).digest(); key=last[i]+4+int.from_bytes(h[:8],'little')%(2**64-1024-last[i]); key=(key&~3)|i; name=int.from_bytes(h[8:12],'little')
            if key>last[i] and key not in taken and name not in taken and name>0xFFFF: break
        else: raise SystemExit('no free key')
        taken.update((key,name)); keys[k]=[key,name]
    S={'%016X'%s['set'][0][0]:s['set'] for s in reversed(json.load(open('gnd/sets.json')))}; SET=dict(dark='30AF22D3AC8AF61E',mid='FB29B870A3D1C980'); src=open('isle/s/draw_is.py').read(); J=eval(re.search(r'^J=(\{.*?\})$',src,re.M)[1]); P={}; BY={}
    for k,i in m['use'].items():
        if 0<=i<13295: BY.setdefault(H.get(k,k),set()).add(i)
    for n,(f,mean) in D.items():
        a,sp,bu=S[SET[J[n][1]]]
        for o in sorted(BY.get(n,())):
            if o in done or tab[o].get('cut'): continue
            t=copy.deepcopy(tab[13297]); t.update(dif=keys[K[n]],spec=sp,bump=bu,base=SET[J[n][1]],kind='asphalt',metres=5.0,tint=[1.0]*3,mean=mean,ground=True,own=True)
            if tab[o].get('raise'): t['raise']=.005
            tab.append(t); P[o]=len(tab)-1
    rm['paved'].update({str(a):b for a,b in P.items()}); assert all(keys[k]==v for k,v in k0.items()) and tab[:14002]==json.load(open('area/match_lines.json'))['table']
    json.dump(keys,open('isle/own_keys.json','w')); json.dump(m,open('isle/match.json','w')); json.dump(rm,open('isle/roadmap.json','w')); TB=13977; G=town.kinds('isle/match.json'); nk=np.arange(30000)
    for i in range(13295):
        if G[i] and not tab[i].get('cut'): nk[i]=TB+int(G[i])-1
    for i in range(4): nk[13295+i]=TB+{0:0,1:2,2:2,3:3}[i]
    np.save('isle/newk.npy',nk); R=np.zeros(30001,bool)
    for k,i in m['use'].items():
        n=H.get(k,k)
        if 0<=i<13295 and G[i] and re.search(r'mntridge|scree|mntearth|mntredearth|shalerock|dryhills_rock|dryhills_shale|soilrock|erodedbank|grassrock|rocksveg',n): R[i]=True
    np.save('isle/ridge.npy',R); print('table',n0,'->',len(tab),'keys',len(k0),'->',len(keys),'new road pictures used for',P,'rocky grounds',int(R.sum()),'grounds',np.bincount(G))

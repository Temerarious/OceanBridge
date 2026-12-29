"""the four picture packs with the new pictures -> tex/packs6 (new files; the installed ones are not touched)"""
import sys,os,glob,json,time; sys.path[:0]=['@TOOLS@']; import ls_pool as Q,ls_own as W; from concurrent.futures import ProcessPoolExecutor
R='@REF@/ref/VISE/scripts'; D='@GAME@/data/ttdb/props/ttdb_props_%d_3.ttpf'
if __name__=='__main__':
    t0=time.time(); keys=json.load(open('isle/own_keys.json')); tt=Q.tools(R); tp=Q.templates(tt,tt.read_pool_directory(D%0)); F={os.path.basename(f).split('.')[0]:f for f in glob.glob('tex/own/*.bin')}; miss=[k for k in keys if k not in F]; assert not miss,miss[:4]; I=[[] for _ in range(4)]
    for k,(key,name) in keys.items():
        w,h=os.path.basename(F[k]).split('.')[1:3]; rec,pc,*_=tp[78 if k.startswith('a_') else 72,int(w),int(h)]; I[key&3].append((key,rec,pc,F[k]))
    os.makedirs('tex/packs6',exist_ok=True); J=[(i,D%i,f'tex/packs6/ttdb_props_{i}_3.ttpf',R,sorted(I[i],key=lambda v:v[0])) for i in range(4)]
    with ProcessPoolExecutor(2) as ex:
        for l in ex.map(W.one_pack,J): print(l,flush=True)
    print('PACKSDONE',round(time.time()-t0),'s')

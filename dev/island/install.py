"""install.py [apply]: swaps the test area's pieces and land tiles in the mod. New lists and model lists are written beside, checked, then put in place; the old ones go to area/undo."""
import sys,os,json,glob,re,shutil,struct,numpy as np
UN=os.environ['LS_UNDO']
sys.path.insert(0,'@TOOLS@'); V='@REF@/'; sys.path.insert(0,V+'ref/VISE/scripts/stream-prop')
import map_types as mt,convert_ls_rage9 as C
RUN='@GAME_MODS@'; A=RUN+'/mods/stream/addon'; P=RUN+'/plugins/gta6-ocean-bridge/addons'; TYP=V+'survey/gtav/vespucci/pilot_vb01/donor/am_electronics.#typ'
OUTS=os.environ['LS_OUTS'].split(';')
def bx(f):
    m=mt.Meta(open(f,'rb').read()[16:]); _,pt=mt._archetypes(m); lo,hi=m.field('CBaseArchetypeDef','bbMin'),m.field('CBaseArchetypeDef','bbMax'); o={}
    for q in pt:
        at=m.where(q,136); b=struct.unpack_from('<3f',m.s,at+lo),struct.unpack_from('<3f',m.s,at+hi)
        for h in (struct.unpack_from('<Q',m.s,at+32)[0],struct.unpack_from('<Q',m.s,at+24)[0]):
            if h: o[h]=b
    return o
new={'props':[p for t in OUTS for p in json.load(open(t+'/11_ls_rest.json'))['props']]}; old=json.load(open(P+'/11_ls_rest.json')); cell=lambda n:n.rsplit('_',1)[0].split('_',1)[1]
sys.path.insert(0,'area/s'); import boxes; cells=boxes.ALL|{(x,y) for x in range(-60,0) for y in range(20,70) if x*254<-8314 and (x+1)*254>-10874 and y*254<12970 and (y+1)*254>11434}; assert not boxes.ALL&{(x,y) for x,y in cells if y<52}; cells={tuple(map(int,c.split(','))) for c in open(os.environ['LS_CELLS']).read().split()}; cells={f'{x:02d}_{-y:02d}'.replace('-','m') for x,y in cells}
gone=[p for p in old['props'] if cell(p['name']) in cells]; keep=[p for p in old['props'] if cell(p['name']) not in cells]; print('cells',len(cells),'old pieces',len(gone),'new',len(new['props']),'kept',len(keep)); assert {cell(p['name']) for p in new['props']}<=cells and len(gone)
B=bx(A+'/lsrest/ls_rest.ztyp'); N={k:v for t in OUTS for k,v in bx(t+'/stream/ls_rest.ztyp').items()}; old['props']=keep+new['props']; h=lambda p:int(p['visual_hash64'],16); rows=[(p['name'],*(N if i>=len(keep) else B)[h(p)]) for i,p in enumerate(old['props'])]
os.makedirs('area/inst',exist_ok=True); open('area/inst/ls_rest.ztyp','wb').write(C.archetypes(mt,open(TYP,'rb').read(),'prop_am_camera_action_01a',rows,6000.0,dicts={p['name'] for p in old['props'] if not p['solid']})); json.dump(old,open('area/inst/11_ls_rest.json','w'),indent=1)
Q=bx('area/inst/ls_rest.ztyp'); print('model list',len(Q),'of',len(rows),'same boxes',all(np.allclose(Q[h(p)],r[1:]) for p,r in zip(old['props'],rows)))
LO=os.environ.get('LS_LAND','area/landout'); NOLAND=bool(os.environ.get('LS_NOLAND'))
land=json.load(open(LO+'/00_ls_land.json')); lgone=json.load(open(LO+'/gone.json')); cur={p['name'] for p in json.load(open(P+'/00_ls_land.json'))['props']}; lnew=[os.path.basename(f) for f in glob.glob(LO+'/stream/*.zdr')]; assert NOLAND or cur-set(lgone)|{n[:-4] for n in lnew}=={p['name'] for p in land['props']}
f=lambda n,d:[x for x in (f'{d}/{n}.zdr',f'{d}/{n}.zdd') if os.path.exists(x)]; IN={os.path.splitext(x)[0]:t for t in OUTS for x in os.listdir(t+'/stream')}; where=lambda n:f(n,IN[n]+'/stream') if n in IN else []; miss=[p['name'] for p in new['props'] if not where(p['name'])]; print('without a file',len(miss)); assert not miss
if sys.argv[1:]!=['apply']: sys.exit()
assert 'vibe' not in os.popen('C:\\Windows\\System32\\tasklist.exe /fi "imagename eq vibe*"').read().lower().replace('no tasks',''),'GAME RUNNING, nothing changed'
U=UN; assert not os.path.exists(U); os.makedirs(U+'/lsrest'); os.makedirs(U+'/lsland'); [shutil.copy(f'{P}/{n}',U) for n in ('00_ls_land.json','11_ls_rest.json')]
for p in gone: [os.rename(x,f'{U}/lsrest/{os.path.basename(x)}') for x in f(p['name'],A+'/lsrest')]
os.rename(A+'/lsrest/ls_rest.ztyp',U+'/lsrest/ls_rest.ztyp')
if not NOLAND: os.rename(A+'/lsland/ls_land.ztyp',U+'/lsland/ls_land.ztyp')
for n in ([] if NOLAND else lgone): os.rename(f'{A}/lsland/{n}.zdr',f'{U}/lsland/{n}.zdr')
for p in new['props']: [shutil.copy(x,A+'/lsrest/') for x in where(p['name'])]
for n in ([] if NOLAND else lnew+['ls_land.ztyp']): shutil.copy(LO+'/stream/'+n,A+'/lsland/')
shutil.copy('area/inst/ls_rest.ztyp',A+'/lsrest/'); shutil.copy('area/inst/11_ls_rest.json',P)
if NOLAND: land=json.load(open(P+'/00_ls_land.json'))
else: shutil.copy(LO+'/00_ls_land.json',P)
for d,L in (('lsrest',old),('lsland',land)):
    have={os.path.splitext(x)[0] for x in os.listdir(f'{A}/{d}') if x[-4:] in ('.zdr','.zdd')}; want={p['name'] for p in L['props']}; print(d,'files',len(have),'listed',len(want),'without file',len(want-have),'unlisted',len(have-want))
print(len(glob.glob(A+'/*/*.zdr')),'single',len(glob.glob(A+'/*/*.zdd')),'grouped')

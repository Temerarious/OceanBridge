import sys; sys.path[:0]=['isle/s','area/s','gnd','@TOOLS@']
import json,os,re,collections,glob,subprocess; from concurrent.futures import ThreadPoolExecutor; import ls_buildings as B
X=glob.glob('@TOOLS@/openrage/*/openrage.exe')[0]; G='D:/Games/Grand Theft Auto V Legacy'
H=json.load(open('gnd/index2.json')); I=json.load(open('rest/index.json')); VEG=re.compile(r'prop_(bush|tree|palm|cactus|weed|joshua|creosote|agave|aloevera|dandy|plant|pot_|grass|fern|cat_tail|coral|veg|s_pine|cedar|desert_iron|yucca|log_|pampas|bamboo|storagetank_xx)|_tree|_bush|hedge|proc_|_w_r_cedar|rus_olive|palm|olive'); EV=re.compile(r'^(farm_burnt|des_farmh|gasstation_ipl_group2|gasparticle|bnkheist_apt_dest|cs1_02_cf_onmission|racetrack|trv1_|.*triaf|crashed_|methtrailer_grp[23]|trailerpark._grp2|cs3_05_water|trevorstrailercoll|plane_crash_trench|koriztempwalls|des_stilthouse_rebuild|.*_party$|.*_(night|evening|morning)$|.*triaf)')
P=[p for p in json.load(open('rest/placed.json')) if p[4] not in I and p[4] in H and p[7] in('LODTYPES_DEPTH_HD','LODTYPES_DEPTH_ORPHANHD') and p[3]=='e']; import boxes; inb=lambda p:boxes.at(p[5])
P=[p for p in P if inb(p) and not EV.search(p[2])]; print('mission sets left out'); Y=collections.Counter(p[2] for p in P); print('map files',len(Y),Y.most_common(60))
veg=[p for p in P if VEG.search(H[p[4]][0])]; S=[p for p in P if not VEG.search(H[p[4]][0])]; json.dump([(H[p[4]][0],p[5]) for p in veg],open('isle/veg.json','w')); b={}
for p in S: b.setdefault(p[4],[]).append(p[5])
L=[[H[h][0],H[h][1],q] for h,q in b.items()]; skip=[l for l in L if B.SKIP_MODEL.search(l[0])]; L=[l for l in L if not B.SKIP_MODEL.search(l[0])]; json.dump(dict(new=L),open('isle/w2/blocks_new.json','w')); print('plants',len(veg),'scenery',sum(len(l[2]) for l in L),'kinds',len(L),'left out by the usual rule',[(l[0],len(l[2])) for l in skip][:12])
A=sorted(l[1] for l in L if not os.path.exists(f'isle/w2/glb/{l[0]}.glb')); Q=[A[i:i+40] for i in range(0,len(A),40)]
def f(b): r=subprocess.run([X,'--game',G,'extract',*b,'-o','isle/w2/glb','--as','glb'],capture_output=True,text=True,errors='replace',stdin=subprocess.DEVNULL); return r.stderr[-200:] if r.returncode else ''
def g(b): subprocess.run([X,'--game',G,'extract',*b,'-o','gnd/rawp'],capture_output=True,stdin=subprocess.DEVNULL)
with ThreadPoolExecutor(8) as ex: e=[v for v in ex.map(f,Q) if v]; list(ex.map(g,Q))
miss=[l for l in L if not os.path.exists(f'isle/w2/glb/{l[0]}.glb')]
for l in miss: subprocess.run([X,'--game',G,'model',l[1],'-o',f'isle/w2/glb/{l[0]}.glb'],capture_output=True,stdin=subprocess.DEVNULL)
print('without a model',[l[0] for l in L if not os.path.exists(f'isle/w2/glb/{l[0]}.glb')][:20],e[:2])

"""which of the four town grounds an old natural picture becomes: 1 dry grass, 2 green grass, 3 earth, 4 sand (0: stays as it is)"""
import re,json; import open_ground_base as B
LUSH=re.compile(r'tranzbsh|ridgescrub|top_moss|og_lushgrass|im_grass07b|im_grass13b|im_grass02|dh_ch02_grass_0[12]|wetlandsgrass2|cm_grassdirt_04|im_forestfloor_0[24]|og_mhgrass|bushcover|mntscrubs3_drk|darkscrub1|lushgrassrock1|mossrock')
DRY=re.compile(r'canyon_grassshale|deshill|im_forestfloor_03|beach_dune_002|cs2_03_farm_0[124]$|scrabl_gras|lushgrassrock3|sandmoss|bchsandveg|grassshale')
EARTH=re.compile(r'lakerubblerock|cs2_03_farm_03$|loosemud|footpath2|mudcrack|forest3|forest5|lushsoilscree|_ground_|desertgrnd|sand_scrabl|dryhills')
SAND=re.compile(r'uwrock_grn|riverrock_grn|bchsand|uwsand|uwshell|lakebed|lakeshoresand|dykesand|coastdirt|_uwg|dessand')
def cls(k):
    for v,r in ((3,re.compile('loosemud')),(2,LUSH),(1,DRY),(4,SAND),(3,EARTH)):
        if r.search(k): return v
    return None
def kinds(f):
    import numpy as np; K=B.kinds(f); m=json.load(open(f)); H=json.load(open('isle/hashnames.json')); old=K.copy()
    for i in range(len(K)):
        if old[i]: K[i]={1:1,2:3,3:3,4:3}[int(old[i])]
    for k,i in m['use'].items():
        if i<0 or i>=13295: continue
        k=H.get(k,k)
        if re.search(r'lod$|decal|_wall|roof',k): continue
        v=cls(k)
        if v and (old[i] or not B.KEEP.search(re.sub('forestfloor|mudcrack(ed)?','',k))):
            K[i]=v; t=str(i)
            if t in (m.get('twin') or {}) and m['twin'][t]<len(m['table']): K[m['twin'][t]]=v
    for k,i in m['use'].items():
        if i>=0 and re.search('_tarp$|dirtyclothes',H.get(k,k)):
            K[i]=0; j=(m.get('twin') or {}).get(str(i)); K[j if j is not None and j<len(m['table']) else i]=0
    for k,i in m['use'].items():
        if i>=0 and re.search('_breaker0',H.get(k,k)): K[i]=0
    return K

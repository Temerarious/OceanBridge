"""regroup.py <count> [apply]: city models without collision become dictionaries of one model, which have their own table in the game"""
import sys,os,json,glob,struct,shutil; from concurrent.futures import ProcessPoolExecutor
T='@TOOLS@'; V='@REF@/ref/VISE/scripts'
sys.path[:0]=['@WORK@/atlas/builder',T,V+'/stream-prop',V]
R='@GAME_MODS@/'; C=R+'mods/stream/addon/lscity/'; O='isle/city_dd/'; U='@BACKUPS@/city-before-regroup-29dec/'
def job(n):
    import ls_land as LL,ls_buildings as B,ls_pictures as P; B.LL=LL
    from formats import contents,split
    b=open(C+n+'.zdr','rb').read(); d=B.grouped(b,n); q=P.pictures(b); r=P.pictures(d); s,g=split(b); s2,g2=split(d)
    ok=bool(q) and q==r and bytes(g)==bytes(g2) and len(s2)-len(s) in range(0x60,0xB0); open(O+n+'.zdd','wb').write(d); return n,ok,len(b),len(d)
if __name__=='__main__':
    props=json.load(open(R+'plugins/gta6-ocean-bridge/addons/10_ls_city.json'))['props']; names=[p['name'] for p in props if not p['solid']][:int(sys.argv[1])]
    if 'apply' not in sys.argv:
        shutil.rmtree(O,ignore_errors=True); os.makedirs(O)
        with ProcessPoolExecutor(8) as ex: X=list(ex.map(job,names,chunksize=8))
        print('made',len(X),'right',sum(x[1] for x in X),'MB before',sum(x[2] for x in X)/1e6,'after',sum(x[3] for x in X)/1e6); bad=[x[0] for x in X if not x[1]]; print('bad',bad[:5])
        import map_types as mt
        m=mt.Meta(open(C+'ls_city.ztyp','rb').read()[16:]); _,pt=mt._archetypes(m); H={int(p['visual_hash64'],16) for p in props if p['name'] in set(names)}; n=0
        for q in pt:
            at=m.where(q,136); h=struct.unpack_from('<Q',m.s,at+32)[0]
            if h in H: struct.pack_into('<QQ',m.s,at+24,h,0); m.s[at+132]=3; n+=1
        open(O+'ls_city.ztyp','wb').write(mt.resource(bytes(m.s),0x000B0000,3)); a=mt.Meta(open(O+'ls_city.ztyp','rb').read()[16:]); _,p2=mt._archetypes(a)
        print('list entries changed',n,'of',len(pt),'read back',len(p2),'grouped',sum(struct.unpack_from('<Q',a.s,a.where(q,136)+24)[0]!=0 for q in p2)); sys.exit(bool(bad) or n!=len(names))
    assert 'vibe.exe' not in os.popen('C:\\Windows\\System32\\tasklist.exe').read().lower(),'GAME RUNNING'
    assert not os.path.exists(U); os.makedirs(U); assert all(os.path.getsize(O+n+'.zdd') for n in names); shutil.copy2(C+'ls_city.ztyp',U)
    for n in names: os.rename(C+n+'.zdr',U+n+'.zdr'); shutil.copy2(O+n+'.zdd',C)
    shutil.copy2(O+'ls_city.ztyp',C); print('city now',len(glob.glob(C+'*.zdr')),'single',len(glob.glob(C+'*.zdd')),'grouped; listed without file',sum(not any(os.path.exists(C+p['name']+e) for e in ('.zdr','.zdd')) for p in props))

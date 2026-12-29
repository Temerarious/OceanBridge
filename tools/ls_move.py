"""Shift the add-on lists by a fixed distance. usage: ls_move.py <from dir> <to dir> <dx> <dy>"""
import json,sys,re
a,b,dx,dy=sys.argv[1],sys.argv[2],float(sys.argv[3]),float(sys.argv[4])
for f in ('00_ls_land','10_ls_city','12_ls_rooms','properties'):
    s=open(f'{a}/{f}.json',encoding='utf-8-sig').read(); d=json.loads(s); n=0
    for o in d.get('props') or d.get('properties'):
        if o.get('region')=='Leonida': continue
        o['x']+=dx; o['y']+=dy; n+=1
    open(f'{b}/{f}.json','w',encoding='utf-8',newline='\n').write(json.dumps(d,indent=1)+'\n')
    e=json.load(open(f'{b}/{f}.json')); k='props' if 'props' in e else 'properties'; o=json.loads(s)[k]
    bad=sum(any(p[q]!=r[q] for q in p if q not in 'xy') or (r['x']-p['x'],r['y']-p['y']) not in ((dx,dy),(0,0)) for p,r in zip(o,e[k]))
    xs=[p['x'] for p in e[k]]; ys=[p['y'] for p in e[k]]; print(f,n,'moved, wrong:',bad,'count same:',len(o)==len(e[k]),'x',min(xs),max(xs),'y',min(ys),max(ys))

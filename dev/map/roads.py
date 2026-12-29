import numpy as np
from PIL import Image,ImageDraw
sec=None; N=[];Lk=[];raw={}
for l in open('g5map/paths.ipl'):
    s=l.strip()
    if not l.startswith('\t') and s.isalpha() or s.isalnum() and not l.startswith('\t'):
        sec=None if s=='end' else s; continue
    if sec: raw.setdefault(sec,[]).append(s.rstrip(',').split(','))
for k,v in raw.items(): print(k,len(v),v[0][:24],len(v[0]))
import pickle; pickle.dump(raw,open('g5paths.pkl','wb'))
V=raw.get('vnod') or raw[max(raw,key=lambda k:len(raw[k][0]) if len(raw[k])>10000 else 0)]

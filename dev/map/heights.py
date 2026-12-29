import struct,numpy as np
from PIL import Image,ImageDraw
b=open('g5map/heightmap.dat','rb').read(); print(b[:60].hex())
e='<' if b[:4]==b'PAMH' else '>'
v=struct.unpack(e+'4s4BIHH6fI',b[:44+4]) if False else None
mg=b[:4]; comp,w,h=struct.unpack(e+'IHH',b[8:16]); mn=struct.unpack(e+'3f',b[16:28]); mx=struct.unpack(e+'3f',b[28:40]); ln,=struct.unpack(e+'I',b[40:44]); print(mg,comp,w,h,mn,mx,ln)
rows=[struct.unpack(e+'HHi',b[44+8*i:52+8*i]) for i in range(h)]; d=np.frombuffer(b[44+8*h:],np.uint8); H=np.zeros((h,w)); n=sum(r[1] for r in rows); L=np.zeros((h,w))
for y,(s,c,o) in enumerate(rows):
    if c: H[y,s:s+c]=d[o+s:o+s+c]; L[y,s:s+c]=d[n+o+s:n+o+s+c]
z=mn[2]+H/255*(mx[2]-mn[2]); print('grid step',(mx[0]-mn[0])/w,(mx[1]-mn[1])/h)
q=open('g5map/distantlights_hd.dat','rb').read(); print(len(q),struct.unpack('>4I',q[:16]))
np.savez('g5hm.npz',z=z,mn=mn,mx=mx)
im=Image.fromarray(np.clip(z*2+40,0,255).astype(np.uint8)[::-1]).resize((w*4,h*4),0).convert('RGB'); D=ImageDraw.Draw(im)
for k in range(-4000,9000,1000):
    X=(k-mn[0])/(mx[0]-mn[0])*w*4; Y=(mx[1]-k)/(mx[1]-mn[1])*h*4
    D.line((X,0,X,im.height),fill=(90,90,0)); D.line((0,Y,im.width,Y),fill=(90,90,0)); D.text((X,2),str(k),fill=(255,255,0)); D.text((2,Y),str(k),fill=(255,255,0))
im.save('g5hm.png'); print(im.size)

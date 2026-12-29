"""road, track and sidewalk pictures of the two towns: the old layout on GTA VI's grain -> isle/drawn"""
import sys,os,json,numpy as np; sys.path[:0]=['gnd/rt']; import draw_rt as D; from PIL import Image,ImageDraw; from concurrent.futures import ProcessPoolExecutor
def lined(n,b):
    a=D.src(n); L=a.mean(2); w=a[...,0]-a[...,2]; yel=(w>.22)&(L>.28); whi=(L>.55)&(w<.2); f=(D.blur((yel|whi).astype(float),1.2)*1.25).clip(0,1); g=f*(D.blur((yel|whi).astype(float),9)>.12); d=D.blur((D.blur((yel|whi).astype(float),3)>.04).astype(float),4).clip(0,1); med=np.median(L[f<.02]); L2=L*(1-d)+med*d
    B=D.base(b); k=B.mean(2)/B.mean()-1; r=D.blur(L2,6)/np.maximum(D.blur(L2,170),.03); o=B*(np.clip(r,.5,1.5)**.4*D.relief(L2)**.8)[...,None]; y=D.blur(yel.astype(float),3)>D.blur(whi.astype(float),3); col=np.where(y[...,None],[.74,.55,.16],[.78,.76,.70])*np.clip(.95+.35*k,.7,1.08)[...,None]; g=(g*np.clip(.93+.9*k,.35,1))[...,None]; return o*(1-g)+col*g
def conc(n):
    m=D.src(n).mean((0,1))*255; g=np.array([128,124,114]); t=.55*(m*.6+m.mean()*.4)+.45*g; return D.surf(n,'slab',.8,1.1,.6,tuple(t))
J={'im_road_001':('lined','dark'),'im_road_004':('lined','mid'),'im_road_007':('left','dark'),'im_road_028':('lined','dark'),'im_freeway_road001':('left','mid'),'im_freeway_road011':('lined','dark'),'im_freeway_road014':('left','dark'),'im_freeway_road003b':('left','dark'),'im_freeway_road005b':('left','mid'),'im_road_002':('surf','dark',.35,.8,.1),'im_road_008_new':('surf','dark',.45,.9,.2),'im_freeway_road002':('surf','mid',.4,.9,.1)}
def left(n,b):
    """only the painted line at the left counts as paint; gravel at the right does not"""
    a=D.src(n).copy(); w=a.shape[1]; L=a.mean(2); m=np.median(L[:,int(w*.3):int(w*.5)]); r=a[:,int(w*.26):]; q=r.mean(2,keepdims=True); a[:,int(w*.26):]=r*np.minimum(1,(m*1.25)/np.maximum(q,.02)); o=D.src; D.src=lambda _:a
    try: return lined(n,b)
    finally: D.src=o
def make(n):
    f,*a=J[n]; o=lined(n,*a) if f=='lined' else left(n,*a) if f=='left' else conc(n) if f=='conc' else getattr(D,f)(n,*a); assert o.shape==(1024,1024,3) and np.isfinite(o).all(); im=Image.fromarray((o*255).clip(0,255).astype(np.uint8)); im.save(f'isle/drawn/tw_{n}.png'); return n,np.asarray(im).mean((0,1)).round().astype(int).tolist()
if __name__=='__main__':
    no=[n for n in J if n not in D.F]; print('no picture',no); [J.pop(n) for n in no]
    with ProcessPoolExecutor(3) as ex: M=dict(ex.map(make,J))
    json.dump({n:[J[n][0],M[n]] for n in J},open('isle/drawn.json','w')); W=Image.new('RGB',(9*220,6*220)); d=ImageDraw.Draw(W)
    for i,n in enumerate(J): W.paste(Image.open(D.F[n]).convert('RGB').resize((216,216)),(i%9*220,i//9*440)); W.paste(Image.open(f'isle/drawn/tw_{n}.png').resize((216,216)),(i%9*220,i//9*440+220)); d.text((i%9*220+3,i//9*440+3),n[-26:],fill='red')
    W.save('isle/drawn.jpg',quality=85); print(len(J),M)

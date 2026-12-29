import sys,numpy as np; O=sys.argv[1]
c=np.load(O+'/tmp/check.npz'); k,new,free=c['kept'],c['new'].copy(),c['free']; q=np.load('rest/land_yield2.npz'); X,Y=-14474,5274; x0,y0=int(q['x0']),int(q['y0']); H,W=new.shape; old=q['z'][Y-y0:Y-y0+H,X-x0:X-x0+W]; e=16; ins=np.zeros((H,W),bool); ins[e+4:-e-4,e+4:-e-4]=True
for r in range(4):
    bad=(new>k-.02)&(new>old+.005)&ins; print('round',r,int(bad.sum()))
    if not bad.any(): break
    for y,x in zip(*np.nonzero(bad)):
        for i in {y//2*2,(y+1)//2*2}:
            for j in {x//2*2,(x+1)//2*2}:
                if not free[i,j]: new[i,j]=min(new[i,j],k[y,x]-.08-.4*r)
    b=new[e:H-e,e:W-e]; b[1::2,::2]=(b[:-1:2,::2]+b[2::2,::2])/2; b[:,1::2]=(b[:,:-1:2]+b[:,2::2])/2
L=np.load('isle/all/land_test.npz'); z=L['z']; z[Y-y0:Y-y0+H,X-x0:X-x0+W]=new; np.savez('isle/all/land_test2.npz',z=z,kind=L['kind'],x0=x0,y0=y0)

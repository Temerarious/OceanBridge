"""left-over pieces of the old loose ground take the paint that is strongest on the new land there"""
import sys,glob,numpy as np
q=np.load(sys.argv[1]+'/tmp/paint.npz'); W=q['W'][...,:3].astype(np.int16); W=np.concatenate([W,255-W.sum(2,keepdims=True)],2); X,Y=int(q['X']),int(q['Y']); B=W.argmax(2); n=m=0; C=np.zeros((4,4),int)
for f in glob.glob(sys.argv[1]+'/tmp/cells/*__open.npz'):
    d=dict(np.load(f)); k=d['k'].astype(int); s=np.flatnonzero((k%30000>=13977)&(k%30000<=13980)); i=np.floor(d['p'][s].mean(1)[:,:2]-[X,Y]).astype(int); ok=((i>=0)&(i<[B.shape[1],B.shape[0]])).all(1); s,i=s[ok],i[ok]
    w=13977+B[i[:,1],i[:,0]]; o=k[s]%30000; np.add.at(C,(o-13977,w-13977),1); n+=len(s); m+=int((o!=w).sum()); k[s]=w+(k[s]//30000)*30000; d['k']=k.astype(d['k'].dtype); np.savez(f,**d)
print('left-over pieces',n,'recoloured',m); print(C)

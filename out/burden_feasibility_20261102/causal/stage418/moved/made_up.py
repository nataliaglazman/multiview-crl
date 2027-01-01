import sys; sys.path.insert(0,'moved')
import numpy as np, price418 as M, slopes418 as Z
g=np.random.default_rng(0); N=400; z=g.normal(size=(N,8)); w=g.normal(size=(8,60)); c=[M.standard(*(z@w*.3+g.normal(size=(N,60)),)*2) for _ in range(2)]
f=np.c_[z[:,0],g.normal(size=N)]; u,v=f+.5*g.normal(size=f.shape),f+.5*g.normal(size=f.shape)
c=[M.nrm(x) for x in c]; idx=M.batches(*c,False); C=c[0]@c[1].T
g1,g2=Z.beyond(u,c[0]),Z.beyond(v,c[1])
for j in range(2):
    pull,room=Z.slopes(*c,g1[:,j],g2[:,j],idx)
    L=lambda d: M.loss(C+d*np.outer(g1[:,j],g2[:,j])-d*C*(g1[:,[j]]**2+g2[:,j]**2)/2,idx,.1)
    print("pull %.4f room %.4f, minus slope by differences %.4f"%(pull,room,-(L(1e-5)-L(-1e-5))/2e-5))
print(Z.plain(*c,f,idx))

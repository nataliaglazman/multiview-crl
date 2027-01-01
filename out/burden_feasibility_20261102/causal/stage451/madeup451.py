"""Both programs on the made-up people of late_scan.py ("half and half", 600)."""
import numpy as np, torch, second451 as S, late_match as M
torch.set_num_threads(4)
def world(seed,n,visible,toward,change=.25,K=40,D=253):
    g=np.random.default_rng(seed); sc=1/np.arange(1,K+1)**.5; w=g.normal(size=K); w/=np.linalg.norm(w*sc); u=w*sc**2; r=g.normal(size=K)*sc; r-=u*(w@r)/(w@u); r/=np.linalg.norm(r/sc)
    b1=g.normal(size=(n,K))*sc; b2=b1+visible*(toward*u+(1-toward)*r)*g.gamma(2,.5,n)[:,None]+g.normal(size=(n,K))*sc*.1; W=g.normal(size=(K,D))*.3; own=g.normal(size=(n,D))*.5
    F=lambda b:b@W+own+g.normal(size=(n,D))*.15; p=g.normal(size=n)*.5; y1=.7*b1@w+p; y2=y1+change; it=lambda y:y[:,None]+g.normal(size=(n,5))*.6
    return F(b1),F(b2),it(y1),it(y2)
a=world(1,600,.5,.5); S.main(*a); M.run(*a,"made-up people",B=500,seeds=(1,2))

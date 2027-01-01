import sys; sys.path.insert(0,'moved')
import numpy as np, mix418 as X, price418 as M
g=np.random.default_rng(0); N=272; z=g.normal(size=(N,8)); w=g.normal(size=(8,60)); c=[M.standard(*((z@w*.3+g.normal(size=(N,60))),)*2) for _ in range(2)]
h=g.normal(size=N); u,v=[(h[:,None]*.6+g.normal(size=(N,40))) for _ in range(2)]
r=X.one(c,u,v)
for l in ("real","shuffled"):
    for k in ("canonical","principal"): print(l,k,np.mean([x[3:8] for x in r if x[1]==l and x[2]==k],0).round(2))

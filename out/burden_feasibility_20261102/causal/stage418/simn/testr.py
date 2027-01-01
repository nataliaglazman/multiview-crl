import time, numpy as np, est418 as N
from sklearn.linear_model import LogisticRegression
r=np.random.default_rng(0); x=r.normal(size=(533,267)); a=(x[:,0]+r.normal(size=533)>0).astype(int)
t=time.time(); w=N.path(x,a,N.PENALTIES); t1=time.time()
for g,c in enumerate(N.PENALTIES):
    m=LogisticRegression(C=1/c,max_iter=10000,tol=1e-10).fit(x,a); print(c, abs(m.coef_[0]-w[g,1:]).max(), abs(m.intercept_[0]-w[g,0]))
print(t1-t)

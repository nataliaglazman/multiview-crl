"""Stage 234's own noise-check generator (noise234.py, unchanged), read by the grid it used and by a wider one.
Where on the grid does the choice land, and what does the wider grid read?"""
import sys, numpy as np
R='/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/'
sys.path[:0]=[R+'stage234',R+'stage212',R+'stage156']
import noise234 as Q, reader_sim as S
from joblib import Parallel, delayed
def one(seed):
    rng=np.random.default_rng([234,seed]); L=rng.standard_normal((Q.N,4)); y=Q.TARGET_WEIGHT*L+rng.standard_normal((Q.N,4)); t=(y-y.mean(0))/y.std(0)
    x=Q.candidates(rng,L,.8)[0]; w=np.hstack([x,rng.standard_normal((Q.N,64))]); out=[]
    for name,f in (('64',x),('128',w)):
        f=(f-f.mean(0))/f.std(0); D=S.sq(f); K={g:np.exp(-g*D) for g in (1e-4,3e-4,1e-3,.003,.01,.03)}
        o=S.read(K,t,{'old':([.003,.01,.03],S.A_OLD),'wide':(list(K),S.A_ALL)})
        pk=o['old'][2]; pw=o['wide'][2]
        out.append((name,S.r2(t,o['old'][0]).mean(),S.r2(t,o['wide'][0]).mean(),np.mean([g==.003 for g,_ in pk]),np.mean([a==1.0 for _,a in pk]),np.mean([a==1.0 and g==.003 for g,a in pk]),float(np.median([g for g,_ in pw])),float(np.median([a for _,a in pw]))))
    return out
if __name__=='__main__':
    r=Parallel(3)(delayed(one)(s) for s in range(6))
    for i in (0,1):
        a=np.array([[float(v) for v in q[i][1:]] for q in r]); m=a.mean(0)
        print(f"{r[0][i][0]} features: read old grid {m[0]:.3f}, wide grid {m[1]:.3f}; chosen at smallest gamma {m[2]:.2f}, at largest alpha {m[3]:.2f}, at both {m[4]:.2f}; wide grid's median gamma {np.median(a[:,5])}, alpha {np.median(a[:,6])}")

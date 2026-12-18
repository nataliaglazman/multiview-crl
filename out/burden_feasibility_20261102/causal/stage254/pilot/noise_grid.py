"""noise234's generator: what 64 pure-noise features do to a read (no true gain), old grid against wide grid."""
import sys, numpy as np
R='/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/'
sys.path[:0]=[R+'stage234',R+'stage212',R+'stage156']
import noise234 as Q, reader_sim as S
from joblib import Parallel, delayed
def one(seed):
    rng=np.random.default_rng([234,seed]); L=rng.standard_normal((Q.N,4)); y=Q.TARGET_WEIGHT*L+rng.standard_normal((Q.N,4)); t=(y-y.mean(0))/y.std(0)
    x=Q.candidates(rng,L,.8)[0]; sets={'64':x,'128a':np.hstack([x,rng.standard_normal((Q.N,64))]),'128b':np.hstack([x,rng.standard_normal((Q.N,64))])}; r={}
    for n,f in sets.items():
        f=(f-f.mean(0))/f.std(0); D=S.sq(f); K={g:np.exp(-g*D) for g in (3e-4,1e-3,.003,.01)}
        o=S.read(K,t,{'old':([.003,.01],S.A_OLD),'wide':(list(K),S.A_ALL)})
        for k in ('old','wide'): r[(n,k)]=S.r2(t,o[k][0])
    return [[r[('128a',k)][c:c+2].mean()-r[('64',k)][c:c+2].mean() for c in (0,2)]+[r[('128a',k)][c:c+2].mean()-r[('128b',k)][c:c+2].mean() for c in (0,2)] for k in ('old','wide')]
if __name__=='__main__':
    a=np.array(Parallel(4)(delayed(one)(s) for s in range(100,116)))
    for i,k in enumerate(('old','wide')):
        print(f"{k} grid: adding 64 noise features changes the read by {a[:,i,:2].mean():+.3f} (sd {a[:,i,:2].std():.3f}); two such noise sets differ by sd {a[:,i,2:].std():.3f}")

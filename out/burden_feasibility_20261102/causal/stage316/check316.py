"""Independent check of stage 316's block reads: own kernel ridge (RBF, 5 folds, settings picked inside the training part)."""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[k]="1"
import json, sys
import numpy as np
from concurrent.futures import ProcessPoolExecutor
D="/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/"
sys.path[:0]=[D+"stage271"]
import core271 as K
F=list(K.NAMES); U=np.load(K.TARGETS151,allow_pickle=True)["unique"].astype(float)
def r2(X,Y):
    n=len(X); rng=np.random.RandomState(7); fold=rng.permutation(n)%5; P=np.zeros_like(Y)
    for f in range(5):
        tr,te=np.where(fold!=f)[0],np.where(fold==f)[0]
        mu,sd=X[tr].mean(0),X[tr].std(0)+1e-9; A,B=(X[tr]-mu)/sd,(X[te]-mu)/sd
        ym=Y[tr].mean(0); y=Y[tr]-ym
        D2=((A[:,None]-A[None])**2).sum(2); E2=((B[:,None]-A[None])**2).sum(2); med=np.median(D2)
        best=[(np.inf,None)]*Y.shape[1]
        for g in (.5/med,2/med):
            w,V=np.linalg.eigh(np.exp(-g*D2)); Vy=V.T@y; KB=np.exp(-g*E2)@V
            for a in (1e-3,1e-2,1e-1,1,10):
                inv=1/(w+a); C=V@(inv[:,None]*Vy); h=(V**2)@inv; loo=((C/h[:,None])**2).mean(0)
                for j in range(Y.shape[1]):
                    if loo[j]<best[j][0]: best[j]=(loo[j],KB@(inv*Vy[:,j])+ym[j])
        P[te]=np.column_stack([b[1] for b in best])
    return 1-((Y-P)**2).mean(0)/Y.var(0)
def job(j):
    arm,p,s=j
    if arm=="C40": c=np.load(D+f"stage286/codes/r275_s{s}.npz")["code_test"][:,:,8*int(p[1:]):8*int(p[1:])+8]
    else: c=np.load(D+f"stage316/codes/{p}_s{s}.npz")[f"test_{arm}"]
    return j,np.min([r2(c[v].astype(float),U) for v in range(2)],0)
if __name__=="__main__":
    arms=[20000,30000,50000,80000,"C40"]; Ps=["g01","g05","g10","g11"]
    with ProcessPoolExecutor(3) as ex: R=dict(ex.map(job,[(a,p,s) for a in arms for p in Ps for s in (166,167,168)]))
    print("own part, weaker view, median of 3 seeds;", " / ".join(map(str,arms)))
    for p in Ps: print(p,"  ".join(f"{F[i]} "+"/".join(f"{np.median([R[(a,p,s)][i] for s in (166,167,168)]):.2f}" for a in arms) for i in (0,2,3,4,6)))

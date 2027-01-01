"""Sizing for the ADNI confounding test, made-up data only. Arms matched to stage 281's lesion reads (R2 .54 and .38). Also a no-difference case, for false alarms. Interval: 1,000 resamples of the 272 held-out people."""
import sys,time,warnings,numpy as np
np.seterr(all='ignore'); warnings.filterwarnings('ignore')
from concurrent.futures import ProcessPoolExecutor
from reader import oof
from size import N,TR,world,studies
K=100; h=np.arange(TR,N)
def one(job):
    from threadpoolctl import threadpool_limits
    seed,qs,weak,tag=job
    with threadpool_limits(limits=1):
        L,codes=world(seed,qs,weak); A,Y=studies(L,seed); r=np.random.default_rng(seed+9); folds=np.array_split(r.permutation(N),5); num,den,u=[],[],[]
        for X in codes:
            P=oof(X,np.c_[L,A,Y],folds); a=(A-P[:,1:1+K])[h]; y=(Y-P[:,1+K:])[h]; num.append(a*(y-a)); den.append(a*a); u.append(((L-P[:,0])[h]**2).mean()/L[h].var())
        W=np.random.default_rng(seed+77).multinomial(len(h),np.full(len(h),1/len(h)),1000).astype(float)
        b=[(n.sum(0)/d.sum(0)).mean() for n,d in zip(num,den)]; B=[((W@n)/(W@d)).mean(1) for n,d in zip(num,den)]
        a0=A[h]-A[h].mean(0); y0=Y[h]-Y[h].mean(0); none=((a0*(y0-a0)).sum(0)/(a0*a0).sum(0)).mean()
        g=B[1]-B[0]
    return tag,b[0],b[1],u[0],u[1],none,np.percentile(g,2.5),np.percentile(g,97.5)
if __name__=='__main__':
    t=time.time(); reps=int(sys.argv[1]); jobs=[]
    for s in range(reps): jobs+=[(100+s,(.58,.42),1.0,'gap loud'),(100+s,(.70,.52),.45,'gap quiet'),(100+s,(.58,.58),1.0,'no gap')]
    with ProcessPoolExecutor(12) as p: R=list(p.map(one,jobs,chunksize=1))
    for tag in('gap loud','gap quiet','no gap'):
        q=np.array([r[1:] for r in R if r[0]==tag]); d=q[:,1]-q[:,0]
        print(f"{tag:10s} worlds {len(q)}  lesion not read {q[:,2].mean():.3f} / {q[:,3].mean():.3f}  no adjustment {q[:,4].mean():.3f}  bias {q[:,0].mean():.3f} / {q[:,1].mean():.3f}  leftover share {np.mean(q[:,0]/q[:,4]):.3f} / {np.mean(q[:,1]/q[:,4]):.3f}")
        print(f"           gap {d.mean():+.3f} sd {d.std():.3f} range {d.min():+.3f}..{d.max():+.3f}  mean interval width {np.mean(q[:,6]-q[:,5]):.3f}",' '.join(f"| gap>={m:.2f} & interval>0: {np.mean((d>=m)&(q[:,5]>0)):.2f}" for m in(0,.02,.03,.04,.05)))
    print(round(time.time()-t),'s')

"""Sizing for two more ADNI rules, made-up data only. Control: two codes that both read the measure well (R2 about .81, as stage 281's ventricle). Size: is the gap in bias what the unread shares say? 200 simulated studies."""
import sys,time,warnings,numpy as np
np.seterr(all='ignore'); warnings.filterwarnings('ignore')
from concurrent.futures import ProcessPoolExecutor
from reader import oof
import size
from size import N,TR,world
K=200; size.K=K; h=np.arange(TR,N)
def one(job):
    from threadpoolctl import threadpool_limits
    seed,qs,tag=job
    with threadpool_limits(limits=1):
        L,codes=world(seed,qs,1.0); A,Y=size.studies(L,seed); r=np.random.default_rng(seed+9); folds=np.array_split(r.permutation(N),5)
        W=np.r_[np.ones((1,len(h))),np.random.default_rng(seed+77).multinomial(len(h),np.full(len(h),1/len(h)),1000)].astype(float); b,u=[],[]
        def slope(a,e): return ((W@(a*(e-a)))/(W@(a*a))).mean(1)
        l=L[h]; m=(W@l)/W.sum(1); v=(W@l**2)/W.sum(1)-m**2
        for X in codes:
            P=oof(X,np.c_[L,A,Y],folds); b.append(slope((A-P[:,1:1+K])[h],(Y-P[:,1+K:])[h])); u.append((W@((L-P[:,0])[h]**2))/W.sum(1)/v)
        a=A[h];y=Y[h];ws=W.sum(1)[:,None]; ma=(W@a)/ws; my=(W@y)/ws; none=(((W@(a*y))/ws-ma*my)/((W@(a*a))/ws-ma**2)-1).mean(1)
        g=b[1]-b[0]; e=g-none*(u[1]-u[0])
    c=lambda x:(x[0],*np.percentile(x[1:],[2.5,97.5]))
    return tag,u[0][0],u[1][0],none[0],b[0][0],b[1][0],*c(g),*c(e)
if __name__=='__main__':
    t=time.time(); reps=int(sys.argv[1]); jobs=[]
    for s in range(reps): jobs+=[(300+s,(.58,.42),'lesions'),(300+s,(.87,.87),'control')]
    with ProcessPoolExecutor(12) as p: R=list(p.map(one,jobs,chunksize=1))
    for tag in('lesions','control'):
        q=np.array([r[1:] for r in R if r[0]==tag]); print(f"{tag}: worlds {len(q)}, not read {q[:,0].mean():.3f}/{q[:,1].mean():.3f}, none {q[:,2].mean():.3f}, bias {q[:,3].mean():.3f}/{q[:,4].mean():.3f}")
        for nm,k in(('gap',5),('gap minus what the rule says',8)):
            x=q[:,k:k+3]; print(f"   {nm}: {x[:,0].mean():+.3f} sd {x[:,0].std():.3f}, interval half-width {np.mean(x[:,2]-x[:,1])/2:.3f}; inside band:",' '.join(f"±{m:.2f} {np.mean((x[:,1]>-m)&(x[:,2]<m)):.2f}" for m in(.03,.04,.05,.06)))
    print(round(time.time()-t),'s')

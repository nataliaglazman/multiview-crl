import sys,time,numpy as np
from concurrent.futures import ProcessPoolExecutor
from reader import oof
N,TR,K=982,710,100
def world(seed,qs,weak):
    """25 hidden factors; the lesion load is one of them. Each code is 512 tanh units of the factors; q sets how much of the lesion the code holds, weak how loudly."""
    r=np.random.default_rng(seed); Z=r.standard_normal((N,25)); L=Z[:,0]; codes=[]
    for q in qs:
        H=Z.copy(); H[:,0]=weak*(np.sqrt(q)*L+np.sqrt(1-q)*r.standard_normal(N)); H[:,1:]=np.sqrt(.8)*H[:,1:]+np.sqrt(.2)*r.standard_normal((N,24))
        B=r.standard_normal((25,512))/5; codes.append(np.tanh(H@B+.3*r.standard_normal(512))+.25*r.standard_normal((N,512)))
    return L,codes
def studies(L,seed):
    r=np.random.default_rng([seed,304]); p=.1+.8/(1+np.exp(-L)); A=(r.random((K,N))<p).astype(float).T; Y=L[:,None]+A+r.standard_normal((N,K)); return A,Y
def bias(A,Y,PA,PY,h): a=(A-PA)[h]; y=(Y-PY)[h]; return (a*y).sum(0)/(a*a).sum(0)-1
def one(job):
    from threadpoolctl import threadpool_limits
    seed,qs,weak,tag=job
    with threadpool_limits(limits=1):
        L,codes=world(seed,qs,weak); A,Y=studies(L,seed); r=np.random.default_rng(seed+9); folds=np.array_split(r.permutation(N),5); h=np.arange(TR,N); out={}
        z=np.zeros_like(A); out['none']=(bias(A,Y,z+A[h].mean(0),z+Y[h].mean(0),h).mean(),1.0)
        for name,X in [('lesion itself',L[:,None])]+[(f'code{i}',c) for i,c in enumerate(codes)]:
            P=oof(X,np.c_[L,A,Y],folds); u=((L-P[:,0])[h]**2).mean()/L[h].var(); out[name]=(bias(A,Y,P[:,1:1+K],P[:,1+K:],h).mean(),u)
    return tag,seed,out
if __name__=='__main__':
    t=time.time(); reps=int(sys.argv[1]); jobs=[]
    for s in range(reps):
        jobs+= [(s,(.72,.50),1.0,'loud'),(s,(.90,.72),.45,'quiet')]
    with ProcessPoolExecutor(12) as p: R=list(p.map(one,jobs))
    for tag in('loud','quiet'):
        q=[o for g,_,o in R if g==tag]
        print(tag,len(q),'worlds')
        for k in('none','lesion itself','code0','code1'):
            b=np.array([o[k][0] for o in q]); u=np.array([o[k][1] for o in q]); n=np.array([o['none'][0] for o in q])
            print(f"  {k:14s} bias {b.mean():.3f} (sd over worlds {b.std():.3f})  leftover share {np.mean(b/n):.3f}  lesion not read {u.mean():.3f}")
        g=np.array([(o['code1'][0]-o['code0'][0]) for o in q]); print('  gap in bias, worse minus better code',g.mean().round(3),'sd',g.std().round(3),'share above 0:',(g>0).mean().round(2))
    print(round(time.time()-t),'s')

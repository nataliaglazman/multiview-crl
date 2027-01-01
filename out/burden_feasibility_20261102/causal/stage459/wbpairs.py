"""Match different parts of the brain across the two scan types, in closed form, against straight-line rivals.
numpy and scipy only. Works on 'views': {(scan type 0/1, part): array people x numbers}. Never prints or saves anything about one person."""
import numpy as np
from scipy.stats import f as Fd, norm, rankdata
def spread1(S): S=S-S.mean(1,keepdims=True); return S/S.std(1,keepdims=True)
def make_parts(mm,half=8,seed=0):
    """mm = voxel positions, left-right axis LAST; mirrored parts from positions only; pairs of parts > 60 mm apart that are not mirror images"""
    mid=np.median(mm[:,2]); p=np.c_[mm[:,:2],np.abs(mm[:,2]-mid)]; g=np.random.default_rng(seed); c=p[g.choice(len(p),half,replace=False)]
    for _ in range(60): d=((p[:,None]-c[None])**2).sum(2); a=d.argmin(1); c=np.array([p[a==i].mean(0) for i in range(half)])
    reg=a+half*(mm[:,2]>mid); n=2*half; cen=np.array([mm[reg==i].mean(0) for i in range(n)]); D=np.sqrt(((cen[:,None]-cen[None])**2).sum(2))
    ok=(D>60)&(np.arange(n)[:,None]%half!=np.arange(n)[None]%half); return reg,ok
def groups_out(X,g,tr,least=5):
    """take the scanner out: every group's mean, learned on the training people; small or unseen groups use the mean of all small groups' training people"""
    X=X.copy(); g=np.asarray(g); u,c=np.unique(g[tr],return_counts=True); big=set(u[c>=least]); lab=np.array([x if x in big else '__small__' for x in g.astype(object)],object); mu=X[tr].mean(0)
    for x in set(lab): r=np.where(lab==x)[0]; t=np.intersect1d(r,tr); X[r]-=(X[t].mean(0) if len(t)>=least else mu)
    return X
def kernel(X,tr): Y=X-X[tr].mean(0); return (Y@Y[tr].T).astype(np.float64)
def patterns(K,tr,m):
    """main patterns, equally loud on the training people, and their spreads; patterns that don't exist (rank) become zeros"""
    w,U=np.linalg.eigh(K[tr]); o=np.argsort(-w)[:m]; w=w[o]; good=w>1e-7*max(w.max(),1e-12); w=np.where(good,w,1.); s=np.sqrt(w/len(tr)); return (K@U[:,o]/np.sqrt(w)/s)*good, s*good
class Coder:
    """views -> codes of k numbers for everybody; learned on tr only, no labels"""
    def __init__(o,views,ok,tr,mmax=32,whole=64,seed=0):
        o.ok=ok; o.tr=tr; o.P=ok.shape[0]; o.n=len(next(iter(views.values()))); K={}; o.Z={}; o.L={}; tot={}
        for sq,X in views.items(): K[sq]=kernel(X,tr); tot[sq]=np.trace(K[sq][tr])/len(tr); z,s=patterns(K[sq],tr,mmax); o.Z[sq]=z.astype(np.float32); o.L[sq]=(s/np.sqrt(tot[sq])).astype(np.float32)
        s=[sum(K[a,q] for q in range(o.P)) for a in(0,1)]; o.whole=min(whole,int(.6*.8*len(tr))); o.A,_=patterns(s[0],tr,o.whole); o.B,_=patterns(s[1],tr,o.whole); o.C,_=patterns(s[0]+s[1],tr,min(256,len(tr)-2)); o.E,_=patterns(sum(K[x]/tot[x] for x in K),tr,min(256,len(tr)-2))
        r=np.random.default_rng([210,seed]); q=tr[r.permutation(len(tr))]; o.va,o.it=q[:len(q)//5],q[len(q)//5:]; o.mmax=mmax; o.cache={}
    def cat(o,a,m,loud): return np.hstack([o.Z[a,q][:,:m]*(o.L[a,q][:m] if loud else 1) for q in range(o.P)])
    def pairs(o,rows,m,ok,loud=False):
        key=(len(rows),m,ok.tobytes(),loud)
        if key not in o.cache:
            a,b=o.cat(0,m,loud),o.cat(1,m,loud); M=(a[rows].T@b[rows]/len(rows))*np.kron(ok,np.ones((m,m),np.float32)); U,s,Vt=np.linalg.svd(M,full_matrices=False); o.cache[key]=(a,b,U,Vt.T)
        return o.cache[key]
    def agree(o,m,ok,k,loud):
        a,b,U,V=o.pairs(o.it,m,ok,loud); c=[]
        A=np.stack([a[o.va][:,q*m:(q+1)*m]@U[q*m:(q+1)*m,:k] for q in range(o.P)]); B=np.stack([b[o.va][:,q*m:(q+1)*m]@V[q*m:(q+1)*m,:k] for q in range(o.P)]); z=lambda x:(x-x.mean(1,keepdims=True))/(x.std(1,keepdims=True)+1e-12)
        R=np.einsum('ink,jnk->ijk',z(A),z(B))/len(o.va); return float(R[ok].mean())
    def parts_code(o,k,ok,loud=False,ms=(8,16,32,64)):
        ms=[m for m in ms if m<=o.mmax and m*o.P>=k]; m=max(ms,key=lambda m:o.agree(m,ok,k,loud)); a,b,U,V=o.pairs(o.tr,m,ok,loud); return a@U[:,:k]+b@V[:,:k]
    def today(o,k,ms=(4,8,16,32,64)):
        f=lambda r,m:(lambda U,s,Vt:(U[:,:k],Vt[:k].T))(*np.linalg.svd(o.A[r][:,:m].T@o.B[r][:,:m]/len(r),full_matrices=False)); best=(-9,None)
        for m in ms:
            if m<k or m>o.whole: continue
            U,V=f(o.it,m); x,y=o.A[o.va][:,:m]@U,o.B[o.va][:,:m]@V; best=max(best,(np.mean([np.corrcoef(x[:,j],y[:,j])[0,1] for j in range(k)]),m))
        if best[1] is None: return None
        m=best[1]; U,V=f(o.tr,m); nz=lambda c:c/c[o.tr].std(0); return nz(o.A[:,:m]@U)+nz(o.B[:,:m]@V)
    def factors(o,k,m,steps=150):
        """factor analysis with one block per part (T1 and FLAIR of a part in the same block): shared factors, everything inside a block is noise of its own"""
        G=np.hstack([np.hstack([o.Z[0,q][:,:m],o.Z[1,q][:,:m]]) for q in range(o.P)]).astype(np.float64); X=G[o.tr]; S=X.T@X/len(X); d=2*m; w,U=np.linalg.eigh(S); Lm=U[:,::-1][:,:k]*np.sqrt(np.maximum(w[::-1][:k]-1,.1)); I=np.eye(k); bl=[slice(q*d,(q+1)*d) for q in range(o.P)]; R=lambda A:A+1e-3*np.eye(d)
        Ps=[R(S[b,b]-.5*Lm[b]@Lm[b].T) for b in bl]
        for _ in range(steps):
            PL=np.vstack([np.linalg.solve(Ps[q],Lm[b]) for q,b in enumerate(bl)]); V=np.linalg.inv(I+Lm.T@PL); B=PL@V; SB=S@B; E=V+B.T@SB; Lm=np.linalg.solve(E.T,SB.T).T; Ps=[]
            for b in bl: D=S[b,b]-Lm[b]@SB[b].T; D=(D+D.T)/2; e,Q=np.linalg.eigh(D); Ps.append((Q*np.maximum(e,1e-3))@Q.T)
        PL=np.vstack([np.linalg.solve(Ps[q],Lm[b]) for q,b in enumerate(bl)]); return G@PL@np.linalg.inv(I+Lm.T@PL)
    def codes(o,sizes,extra=False,fa=(8,16)):
        r={}; same=np.eye(o.P,dtype=bool)
        for m in(8,16,32,64):
            if m>o.mmax: continue
            G=np.hstack([o.cat(0,m,False),o.cat(1,m,False)]); g,_=patterns(kernel(G,o.tr),o.tr,max(sizes)); r.update({(f'autoencoder, two steps ({m} per part)',k):g[:,:k] for k in sizes})
        for k in sizes:
            r['autoencoder',k]=o.C[:,:k]; r['autoencoder, equally loud parts',k]=o.E[:,:k]; r['different parts',k]=o.parts_code(k,o.ok); r['draw the other part',k]=o.parts_code(k,o.ok,True)
            t=o.today(k); 
            if t is not None: r["today's match",k]=t
            if extra: r['same part',k]=o.parts_code(k,same)
            for m in fa:
                if k<=64: r[f'factor analysis, a block per part ({m} per part and scan)',k]=o.factors(k,m)
        r['all patterns',2*o.whole]=np.hstack([o.A,o.B]); return r
def cov_basis(cov): c=np.c_[np.ones(len(cov)),cov]; return c
def read_new(c,y,cov,tr,te,lams=10.**np.arange(-1,5.1,.5)):
    """what the code tells about y beyond the covariates, in new people: returns (y without covariates, prediction) for te; covariates unpenalised, exact leave-one-out"""
    F=np.isfinite(y)&np.isfinite(cov).all(1); t=tr[F[tr]]; W=cov_basis(cov); Q,R=np.linalg.qr(W[t]); by=np.linalg.solve(R,Q.T@y[t]); bc=np.linalg.solve(R,Q.T@c[t]); ry=y-W@by; rc=c-W@bc; sd=rc[t].std(0)+1e-12; rc=rc/sd; h0=(Q**2).sum(1)
    U,s,Vt=np.linalg.svd(rc[t],full_matrices=False); Uy=U.T@ry[t]; best=(1e300,None)
    for l in lams:
        d=s*s/(s*s+l); e=(ry[t]-U@(d*Uy))/np.maximum(1-h0-(U*U*d).sum(1),1e-3); q=float((e**2).mean())
        if q<best[0]: best=(q,Vt.T@(s/(s*s+l)*Uy))
    p=rc@best[1]; ry=np.where(F,ry,np.nan); return ry[te],p[te]
def r2(y,p): o=np.isfinite(y); return 1-((y[o]-p[o])**2).sum()/((y[o]-y[o].mean())**2).sum()
def link_p(c,Y,cov):
    """p of a link between a code and each column of Y (no missing), given covariates"""
    W=cov_basis(cov); Q,_=np.linalg.qr(W); Y=Y-Q@(Q.T@Y); c=c-Q@(Q.T@c); q,R=np.linalg.qr(c); keep=np.abs(np.diag(R))>1e-8*np.abs(np.diag(R)).max(); q=q[:,keep]; k=q.shape[1]; ss=((q.T@Y)**2).sum(0); d=len(Y)-W.shape[1]-k; F=(ss/k)/(((Y**2).sum(0)-ss)/d); return Fd.sf(F,k,d)
def normal_scores(y): o=np.isfinite(y); r=np.full(len(y),np.nan); r[o]=norm.ppf((rankdata(y[o])-.5)/o.sum()); return r

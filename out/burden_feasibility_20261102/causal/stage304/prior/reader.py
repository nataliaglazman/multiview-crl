"""A stand-in for stage 281's wide reader: ridge, then an RBF kernel ridge on what is left, every setting chosen per label by leave-one-out. Five folds. Made-up data only."""
import numpy as np; np.seterr(all="ignore")
RIDGE=np.logspace(-3,5,17); GAMMAS=np.array([1/8,1/2,1,2]); ALPHAS=np.logspace(-3,2,6)
def loo_pick(vals,vecs,Y,pens):
    """best penalty per label by leave-one-out; returns dual weights"""
    P=vecs.T@Y; best=np.full(Y.shape[1],np.inf); W=np.zeros_like(Y); sq=vecs**2
    for a in pens:
        g=1/(vals+a); C=vecs@(P*g[:,None]); d=sq@g            # C = (K+aI)^-1 Y ; d = diag of the inverse
        s=((C/d[:,None])**2).mean(0); m=s<best; best[m]=s[m]; W[:,m]=C[:,m]
    return W,best
def predict(Xf,Xh,Yf):
    mu=Yf.mean(0); R=Yf-mu; Kf=Xf@Xf.T; v,V=np.linalg.eigh(Kf); W,_=loo_pick(np.clip(v,0,None),V,R,RIDGE)
    lin_h=(Xh@Xf.T)@W; res=R-Kf@W
    sf=(Xf**2).sum(1); sh=(Xh**2).sum(1); D=np.clip(sf[:,None]+sf[None]-2*Kf,0,None); Dh=np.clip(sh[:,None]+sf[None]-2*(Xh@Xf.T),0,None)
    bs=np.full(Yf.shape[1],np.inf); out=np.zeros((len(Xh),Yf.shape[1]))
    for g in GAMMAS/Xf.shape[1]:
        v,V=np.linalg.eigh(np.exp(-g*D)); W,s=loo_pick(np.clip(v,0,None),V,res,ALPHAS); m=s<bs
        if m.any(): bs[m]=s[m]; out[:,m]=(np.exp(-g*Dh)@W[:,m])
    return mu+lin_h+out
def oof(X,Y,folds):
    P=np.zeros_like(Y)
    for h in folds:
        f=np.setdiff1d(np.arange(len(Y)),h); m,s=X[f].mean(0),X[f].std(0)+1e-9
        P[h]=predict((X[f]-m)/s,(X[h]-m)/s,Y[f])
    return P

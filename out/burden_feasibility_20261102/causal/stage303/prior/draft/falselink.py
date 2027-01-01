"""How often does a lost feature leave a false link? True factors only (main dataset's 1,000 test people) plus an unlinked spot; no trained code is read. Two clinical variables share the spot and have no link. The stand-in code holds the seven factors with the unread shares seen in stage 298's codes, and the spot at a chosen unread share."""
import glob,json,numpy as np
np.seterr(all='ignore')
b=np.load(sorted(glob.glob('bundles/*fixedpos_abl_codebatch_predict1_c10_20k_a100_s36.npz'))[0],allow_pickle=True); Z=b['z_content'].astype(float); Z=(Z-Z.mean(0))/Z.std(0); N=len(Z)
other=np.array([.02,.05,.10,.03,.06,.09,.15]); R=2000
def blur(x,u,r): return x if u==0 else x*np.sqrt(1-u)+r.standard_normal(x.shape)*np.sqrt(u)
for share in(.10,.25):
    print(f'spot explains {share:.0%} of each clinical variable')
    for u in(0,.16,.58,.725,1):
        hit=[];off=[];pc=[]
        for s in range(R):
            r=np.random.default_rng([s,5]); S=r.standard_normal(N); i,j=r.choice(7,2,replace=False); g=r.choice((-1,1),4)
            rest=np.sqrt(1-share-.25); e=r.standard_normal((N,2))*rest
            V=[g[0]*np.sqrt(share)*S+g[1]*.5*Z[:,i]+e[:,0], g[2]*np.sqrt(share)*S+g[3]*.5*Z[:,j]+e[:,1]]
            Vo=[r.standard_normal(N)*np.sqrt(share)+g[1]*.5*Z[:,i]+e[:,0], g[2]*np.sqrt(share)*S+g[3]*.5*Z[:,j]+e[:,1]]
            X=np.c_[np.ones(N),np.column_stack([blur(Z[:,k],other[k],r) for k in range(7)]),(blur(S,u,r) if u<1 else np.zeros(N))]
            Q,_=np.linalg.qr(X[:,:-1] if u==1 else X)
            for v,o in((V,hit),(Vo,off)):
                a,c=[w-Q@(Q.T@w) for w in v]; q=a@c/np.sqrt((a@a)*(c@c)); o.append(abs(np.arctanh(q))*np.sqrt(N-X.shape[1]-2)>1.96)
                if o is hit: pc.append(abs(q))
        print(f"  unread share {u:<5}: false link in {np.mean(hit):.0%} of studies (leftover correlation {np.mean(pc):.3f}); when the two share nothing {np.mean(off):.0%}")

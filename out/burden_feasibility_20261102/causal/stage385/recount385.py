import numpy as np, json
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.kernel_ridge import KernelRidge
from sklearn.model_selection import GridSearchCV, cross_val_predict, KFold
from sklearn.metrics import r2_score
C="out/burden_feasibility_20261102/causal/stage385/codes/"
z0=None
for arm,ss in (("contrastive",range(66,76)),("old_autoencoder",range(66,71)),("AE-shift",range(66,71))):
    for v in ("emb_view1","emb_view2"):
        o=[]
        for s in ss:
            d=np.load(C+f"{arm}_s{s}.npz"); y=d["z_own"][:,2]; z0=y if z0 is None else z0; assert np.array_equal(y,z0)
            m=GridSearchCV(make_pipeline(StandardScaler(),KernelRidge(kernel="rbf")),{"kernelridge__alpha":[.01,.1,1],"kernelridge__gamma":[.003,.01,.03,.1]},cv=4)
            y=(y-y.mean())/y.std(); o.append(r2_score(y,cross_val_predict(m,d[v],y,cv=KFold(5,shuffle=True,random_state=1))))
        print(arm,v,np.round(o,3),"mean",round(np.mean(o),3))
r=json.load(open(C+"result.json")); b=r["bias"]
for h in ("T1","FLAIR","both"):
    c,o,a=[np.array([b[f"{k}|{s}|{h}"] for s in range(66,71)]) for k in ("contrastive","old autoencoder","AE-shift")]; print(h,"bias per seed contrastive",c.round(3),"old",o.round(3),"shift",a.round(3))

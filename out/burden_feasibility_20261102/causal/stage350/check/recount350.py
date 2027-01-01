import pickle,glob,json,sys
import numpy as np
S=sys.argv[1]
def L(n):return pickle.load(open(f"{S}/p/{n}.pkl","rb"))["result"]
im=L("image_s0"); r=im["r2"]; print({k:(type(v),getattr(v,'shape',list(v) if isinstance(v,dict) else None)) for k,v in im.items()})
best=np.maximum(np.asarray(r["T1"]["kernel"]),np.asarray(r["FLAIR"]["kernel"]))
def pt(n):
    x=L(n); return (np.asarray(x["r2h"]["T1"]["kernel"])+np.asarray(x["r2h"]["FLAIR"]["kernel"]))/2,(x["boot"]["T1"]+x["boot"]["FLAIR"])/2
def three(a):
    v=[pt(f"{a}_s{s}") for s in (42,1,2)]; p=np.stack([x[0] for x in v]);b=np.stack([x[1] for x in v])
    return (np.sort(p,0)[1],np.sort(b,0)[1]),(p.mean(0),b.mean(0)),v
W=pt("W16_s0");(E,Ea,Ev)=three("R512");(R,Ra,Rv)=three("C512")
m=len(best)//2; print("measures",m,"draws",W[1].shape, "blas" )
def ci(p,b,k): 
    q=np.sort(b[:,k].mean(1));lo,hi=np.quantile(q,[.025,.975]); return p[k].mean(),lo,hi,(q<.03).mean()
w=lambda g:"NOT ENOUGH" if g[0]>=.03 and g[1]>0 else "ENOUGH" if g[0]<=.01 and g[2]<.03 else "UNCLEAR"
f=lambda x:"%.5f [%.4f, %.4f], draws below .03: %.2f"%tuple(x)
for t,n in enumerate(("whole","own")):
    k=t*m+np.flatnonzero(best[t*m:(t+1)*m]>=.05 if 0 else best[t*m:(t+1)*m]>=float(sys.argv[2]))
    print("==",n,len(k)); 
    for l,x in (("ER mid",E),("ER avg",Ea),("W16",W),("R mid",R),("R avg",Ra)): print(l,f(ci(*x,k)))
    for l,a,b in (("ER-W16",E,W),("ERavg-W16",Ea,W),("W16-R",W,R),("ER-R",E,R),*((f"ERs{s}-W16",v,W) for s,v in zip((42,1,2),Ev))):
        g=ci(a[0]-b[0],a[1]-b[1],k); print(l,f(g),w(g))
    d=lambda a:a[:,k].mean(1); s=(d(W[1])-d(R[1]))/(d(E[1])-d(R[1]))
    pp=lambda a:a[0][k].mean(); print("share",(pp(W)-pp(R))/(pp(E)-pp(R)),np.quantile(s,[.025,.975]), "ER ahead in",int((E[0][k]>W[0][k]).sum()))
    for c in (1,2,4,8,15):
        v=[pt(x.split('/')[-1][:-4])[0][k].mean() for x in sorted(glob.glob(f"{S}/p/K{c:02d}d*.pkl"))]; print(c,"n",len(v),"%.4f %.4f %.4f"%(np.mean(v),min(v),max(v)), "gap to ER with each set: %.4f to %.4f"%(pp(E)-max(v),pp(E)-min(v)))
for p in sorted(glob.glob(S+"/c/*.json"),key=lambda x:int(x.split('/s')[-1][:-5])):
    c=json.load(open(p)); print(c["seed"],c["stop"]," ".join("%.3f"%x["heldout_loss"] for x in c["curve"]))

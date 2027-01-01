import numpy as np, glob
from collections import defaultdict
G={"VENT (6)":["ST37SV","ST96SV","ST30SV","ST89SV","ST127SV","ST9SV"],
"MTL (12)":["ST29SV","ST88SV","ST12SV","ST71SV","ST24CV","ST24TA","ST83CV","ST83TA","ST44CV","ST44TA","ST103CV","ST103TA"],
"DGM (8)":["ST61SV","ST120SV","ST16SV","ST75SV","ST53SV","ST112SV","ST42SV","ST101SV"]}
G["VENT+MTL (18)"]=G["VENT (6)"]+G["MTL (12)"]
G["hippo+temporal horns (4)"]=["ST29SV","ST88SV","ST30SV","ST89SV"]
G["hippocampus (2)"]=["ST29SV","ST88SV"]; G["temporal horns (2)"]=["ST30SV","ST89SV"]; G["fourth ventricle"]=["ST9SV"]
S={}
def scores(c,h):
    if (c,h) not in S:
        g={}
        for p in glob.glob(f"bias_{c}_{h}_*.npz"):
            z=np.load(p); w=list(z['ways'].astype(str))
            for m,x in enumerate(z['names'].astype(str)): g[x]=dict(reading=1-z['unread'][:,:,m],bias=z['bias'][:,w.index('a tenth'),:,m],usual=z['bias'][:,w.index('as now'),:,m],price=np.repeat(z['price'][None,:,m],len(z['unread']),0))
        assert len(g)==253,(c,h,len(g)); S[c,h]=g
    return S[c,h]
allm=sorted(scores('F16','side'))
G["cortex (205)"]=[m for m in allm if m[-2:]!='SV']
G["other deep (30)"]=[m for m in allm if m[-2:]=='SV' and m not in G["VENT+MTL (18)"]]
pick=np.random.default_rng(344).integers(0,3,(1000,3))
mid=lambda v: np.median(v,axis=0)
def line(x,alone):
    if alone: return mid(x)
    return np.concatenate([[mid(x[:,0])],[mid(x[pick[d],d+1]) for d in range(1000)]])
def avg(c,scans,what,ms):
    hs=("T1","FLAIR") if scans=="one" else ("side",)
    return np.mean([np.mean([scores(c,h)[m][what] for m in ms],0) for h in hs],0)
P=[("1mm regions, seed 42 vs AE one copy","F16","Ap",True),("1mm whole, loss only","R1e","P1e",False),("2mm whole vs tuned AE","Se","T40",False),("2mm whole, loss only","Se","Qe",False)]
for g,ms in G.items():
    print("==",g)
    for nm,a,b,one in P:
        for sc in ("both","one"):
            out=[]
            for what in ("bias","usual","reading"):
                x,z=avg(a,sc,what,ms),avg(b,sc,what,ms)
                if one: x=x[:1]
                al=one
                sgn=1 if what=="reading" else -1
                lx,lz=line(x,al),line(z,al); gap=sgn*(lx-lz); lo,hi=np.percentile(gap[1:],[2.5,97.5])
                if what!="reading": 
                    r=100*(1-lx/lz); rl,rh=np.percentile(r[1:],[2.5,97.5]); out.append(f"{what} {lx[0]:.3f}/{lz[0]:.3f} gap {gap[0]:+.3f} [{lo:+.3f},{hi:+.3f}] less {r[0]:.0f}% [{rl:.0f},{rh:.0f}]")
                else: out.append(f"read {lx[0]:.3f}/{lz[0]:.3f} {gap[0]:+.3f} [{lo:+.3f},{hi:+.3f}]")
            print(f"  {nm:38s} {sc:4s} | "+" | ".join(out))

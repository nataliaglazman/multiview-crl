import numpy as np, glob, json, csv, sys
meas={m['name']:m for m in json.load(open('/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage371/measures371.json'))['measures']}
S={}
def scores(c,h):
    if (c,h) not in S:
        g={}
        for p in glob.glob(f"bias_{c}_{h}_*.npz"):
            z=np.load(p); w=list(z['ways'].astype(str))
            for m,x in enumerate(z['names'].astype(str)): g[x]=dict(reading=1-z['unread'][:,:,m],bias=z['bias'][:,w.index('a tenth'),:,m])
        assert len(g)==253; S[c,h]=g
    return S[c,h]
G={"Lateral ventricles":["ST37SV","ST96SV"],"Temporal horns":["ST30SV","ST89SV"],"Third ventricle":["ST127SV"],"Fourth ventricle":["ST9SV"],"Hippocampus":["ST29SV","ST88SV"],"Amygdala":["ST12SV","ST71SV"],
"Deep grey matter":["ST61SV","ST120SV","ST16SV","ST75SV","ST53SV","ST112SV","ST42SV","ST101SV"]}
used={m for v in G.values() for m in v}
G["Other inner measures"]=[m for m in meas if m.endswith('SV') and m not in used]
for t,n in (("SA","Cortical area"),("CV","Cortical volume"),("TA","Cortical thickness")): G[n]=[m for m in meas if m.endswith(t)]
assert sum(map(len,G.values()))==253
G["All six ventricle measures"]=G["Lateral ventricles"]+G["Temporal horns"]+G["Third ventricle"]+G["Fourth ventricle"]
G["All 253, families alike"]=None
pick=np.random.default_rng(344).integers(0,3,(1000,3)); mid=lambda v:np.median(v,axis=0)
def line(x,alone): return mid(x) if alone else np.concatenate([[mid(x[:,0])],[mid(x[pick[d],d+1]) for d in range(1000)]])
def avg(c,h,what,ms):
    s=scores(c,h)
    if ms is None: return np.mean([np.mean([s[m][what] for m in s if m.endswith(f)],0) for f in ("SV","SA","CV","TA")],0)
    return np.mean([s[m][what] for m in ms],0)
P=[("16 regions, 1 mm","F16","Ap",True),("Whole brain, 1 mm","R1e","P1e",False),("Whole brain, 2 mm, tuned autoencoder","Se","T40",False),("Whole brain, 2 mm","Se","Qe",False)]
w=csv.writer(sys.stdout); w.writerow("group,measures,comparison,bias contrastive,bias autoencoder,less bias %,low,high,bias gap,gap low,gap high,reading contrastive,reading autoencoder,reading gap,low,high".split(","))
for g,ms in G.items():
    for nm,a,b,one in P:
        r=[]
        for what in ("bias","reading"):
            x,z=avg(a,"side",what,ms),avg(b,"side",what,ms)
            if one: x=x[:1]
            r.append((line(x,one),line(z,one)))
        (bx,bz),(rx,rz)=r; q=100*(1-bx/bz); k=rx-rz; g0=bz-bx
        w.writerow([g,253 if ms is None else len(ms),nm,*(f"{v:.3f}" for v in (bx[0],bz[0])),*(f"{v:.1f}" for v in (q[0],*np.percentile(q[1:],[2.5,97.5]))),*(f"{v:.4f}" for v in (g0[0],*np.percentile(g0[1:],[2.5,97.5]))),*(f"{v:.3f}" for v in (rx[0],rz[0],k[0],*np.percentile(k[1:],[2.5,97.5])))])

import json, numpy as np
from pathlib import Path
H=Path(__file__).parent; N=[x["name"] for x in json.loads((H/"../../../stage371/measures371.json").read_text())["measures"]]
mine={k:np.stack([np.load(H/f"code_c{s}_0_side.npz")[k] for s in (42,1,2)]) for k in ("bias","usual","unread","price")}
old={k:np.full((3,1001,253),np.nan) for k in mine}
for i in range(18):
    with np.load(H/f"bias_R1_side_{i}.npz") as d:
        at=[N.index(x) for x in d["names"].astype(str)]; w=d["ways"].astype(str).tolist()
        if i==0: print({k:d[k].shape for k in d.files if k!="names"}, w)
        old["bias"][:,:,at]=d["bias"][:,w.index("a tenth")]; old["usual"][:,:,at]=d["bias"][:,w.index("as now")]
        old["unread"][:,:,at]=d["unread"]; old["price"][:,:,at]=d["price"]
for k in mine:
    g=np.abs(mine[k]-old[k]); print(k,"whole people",g[:,0].max(),"any resample",g.max(),"measures over 1e-6 per run",[(g[r].max(0)>1e-6).sum() for r in range(3)],"mean over 253, any resample",np.abs((mine[k]-old[k]).mean(2)).max(),"top measures",np.sort(g.max((0,1)))[-6:].round(7))
g=np.abs(mine["bias"]-old["bias"]); r,b,j=np.argwhere(g>5e-4).T; print("over 5e-4:",len(r),"of",g.size,"values; runs",set(r.tolist()),"measures",{N[x] for x in j}, "their whole-people distance",[g[a,0,x] for a,x in set(zip(r.tolist(),j.tolist()))])
print("measures that differ over 1e-6:",[(int(a),N[x],float(g[a,0,x]),float(g[a,:,x].max())) for a,x in np.argwhere(g.max(1)>1e-6)])

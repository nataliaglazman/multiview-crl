"""Measure and freeze without reading outcome labels."""
import json
import os
import time
import numpy as np
import torch

from inputs import S, N, SIDES, BANKS, roster, configure, features, code, digest, source_hash
from predict import run

SCRIPTS = ("inputs.py","predict.py","measure.py","rules.md")


def controls():
    rows = []
    for seed in range(3):
        rng = np.random.default_rng(seed+379)
        shared = rng.normal(size=(3000,7))
        private = rng.normal(size=(2,3000))
        # Local patches with seven shared directions, one private component and independent noise.
        y = np.stack([np.column_stack([shared+.05*rng.normal(size=shared.shape),p]) for p in private])
        y = torch.as_tensor(y,dtype=torch.float64,device="cuda")
        local = y.transpose(0,1)[:,:,None,:].float().expand(-1,-1,5,-1).contiguous()
        indices = torch.tensor([[k,0] for k in SIDES],device=y.device)
        centered = y-y[:,:N].mean(1,keepdim=True)
        gram = (centered@centered.transpose(1,2))[:,None].expand(-1,5,-1,-1)
        extras = rng.normal(size=(2,3000))
        rot = np.linalg.qr(rng.normal(size=(8,8)))[0]
        for kind in ("intact","dropped","replacement","bent"):
            z = np.stack([np.column_stack([shared,a]) for a in extras])
            if kind=="dropped":
                z[:,:,6]=0.
            if kind=="replacement":
                z[:,:,6]=private
            if kind=="bent":
                shear = 1.5*np.sin(3*z[:,:,0]+z[:,:,1])
                z[:,:,6] += shear
                np.testing.assert_allclose(z[:,:,6]-shear,np.stack([shared[:,6]]*2),atol=1e-12)
            r,_ = run(torch.tensor(z@rot,device="cuda"),gram,local,indices)
            rows.append(dict(seed=seed,kind=kind,local=r["local_best"],whole=r["whole_best"]))
        print("Control series",seed+1,flush=True)
    (S/"controls.json").write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n")


def main():
    configure()
    start = time.time()
    scripts = {s:digest(S/s) for s in SCRIPTS}
    dest = S/"blind"
    dest.mkdir(exist_ok=True)
    if not (S/"controls.json").exists():
        controls()
    stamps = {"scripts":scripts,"banks":{},"models":{},"controls":digest(S/"controls.json")}
    rows = {}
    current = None
    for row in roster():
        g,i,n,p,b,f = row
        if current!=b:
            current=b
            gram,loc,idx = features(b)
            stamps["banks"][b] = source_hash(S/f"features_{b}.pt")
            print("Inputs verified",b,len(idx),flush=True)
        x = code(row)
        jfile = dest/(n+".json")
        data = dest/(n+".npz")
        given = dict(code=digest(f),bank=stamps["banks"][b],scripts=scripts)
        if jfile.exists():
            out = json.loads(jfile.read_text())
            assert out["source"] == given and digest(data)==out["data"]
        else:
            result,arrays = run(x,gram,loc,idx)
            assert all(np.isfinite(v).all() for v in arrays.values())
            np.savez(data,**arrays)
            out = dict(source=given, data=digest(data),result=result)
            tmp = jfile.with_suffix(".tmp")
            tmp.write_text(json.dumps(out,allow_nan=False)+"\n")
            os.replace(tmp,jfile)
        rows[n]=out["result"]
        stamps["models"][n]=digest(jfile)
        if len(rows)==1 or len(rows)%10==0:
            print(len(rows), "models frozen,", round(time.time()-start,1),"seconds",flush=True)
    assert len(rows)==130
    path = S/"scores_before_join.json"
    path.write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n")
    stamps["scores"]=digest(path)
    (S/"manifest.json").write_text(json.dumps(stamps,indent=2)+"\n")
    print("All rows frozen",stamps["scores"])


if __name__ == "__main__":
    main()

"""Batch runner for single-checkpoint diagnostics. The output has no recovery labels."""
import csv
import json
import time
import numpy as np
import torch

from inventory import S, ROOT, OLD, D, BANKS, roster, digest, discrepancy
from residuals import calculate, scores


def source(f):
    # Only these four arrays are ever unpacked. No latent, anatomy or outcome array.
    with np.load(f,allow_pickle=False) as z:
        arrays = [np.concatenate([z[k+"_train"],z[k+"_test"]],axis=1).transpose(1,0,2)
                  for k in ("code","gap")]
    assert arrays[0].shape[:2] == (3000,2) and arrays[1].shape == (3000,2,64)
    return arrays


def verify(name,p,b,f,code):
    model = digest(p/"model.pt")
    if b == "main":
        with np.load(f) as z, np.load(OLD/"blind"/(name+".npz")) as ref:
            meta = json.loads(str(z["meta"]))
            assert (meta["run"],meta["step"],(ROOT/meta["bank"]).resolve(),meta["t1key"]) == (
                    p.name,20000,BANKS[b].resolve(),"t1_04")
            assert ref["model"] == model
            train = discrepancy(code[:512].transpose(1,0,2),ref["train"])
            test = discrepancy(code[2000:].transpose(1,0,2),ref["raw"])
        with np.load(D/"causal"/(p.name+".npz")) as saved:
            archived = np.stack([saved["emb_view1"],saved["emb_view2"]])
            assert np.array_equal(code[2000:].transpose(1,0,2),archived)
        if max(train,test) > .001:
            assert max(json.loads((S/"precision.json").read_text())[name]) <= .001
            assert "precision" in json.loads((OLD/"replay.json").read_text())[name]
        return dict(checkpoint=model,train=train,test=test,exact_archive=True)
    with np.load(f) as z:
        assert z["script"] == digest(S/"extract.py") and z["checkpoint"] == model
        assert z["rms"] <= .001
        return dict(checkpoint=model,test=float(z["rms"]))


def main():
    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(device,torch.__version__,flush=True)
    def tensor(a):
        return torch.as_tensor(np.ascontiguousarray(a),dtype=torch.float64,device=device)

    sources = {}
    for bank in BANKS:
        with np.load(S/f"images_{bank}.npz") as z:
            sources[bank] = tensor(np.concatenate([z["train"],z["test"]],axis=1).transpose(1,0,2))
    dest = S/"blind"
    dest.mkdir(exist_ok=True)
    rows = []
    inventory = {}
    version = [digest(S/file) for file in ("measure.py","inventory.py","residuals.py","rules.md","images.py")]
    start = time.time()
    for j,(_,_,name,p,b,f) in enumerate(roster(),1):
        code,gap = source(f)
        record = verify(name,p,b,f,code)
        path = dest/f"{name}.npz"
        info = [record["checkpoint"],digest(f),digest(S/f"images_{b}.npz"),*version]
        if path.exists():
            with np.load(path) as z:
                assert z["sources"].tolist() == info
                proj = {k:z[k] for k in z if k!="sources"}
        else:
            proj = calculate(tensor(code),sources[b],tensor(gap),2000)
            tmp = path.with_suffix(".tmp.npz")
            np.savez(tmp,**proj,sources=info)
            tmp.replace(path)
        out = scores(proj)
        assert all(np.isfinite(list(out.values())))
        rows.append(dict(name=name,**out,flag=int(out["scan"]>.50)))
        inventory[name] = dict(**record,measurement=digest(path))
        if j==1 or j%10==0:
            print(j, "verified and scored after",round(time.time()-start,1),"s",flush=True)
    assert len(set(r["checkpoint"] for r in inventory.values())) == len(rows) == 130
    table = S/"scores_before_join.csv"
    with table.open("w",newline="") as f:
        w = csv.DictWriter(f,rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    manifest = dict(frozen=digest(table),inputs=version,models=inventory)
    (S/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print("Single-model scores frozen",manifest["frozen"])


if __name__ == "__main__":
    main()

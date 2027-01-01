"""Recover per-factor predictions for the 45 original models archived with spectrum only."""
import csv
import json
import numpy as np
import torch

from inputs import S, OLD, roster, configure
from report import freeze_check


def spectrum(y,p):
    w=np.linalg.inv(np.linalg.cholesky(np.cov(y.T)))
    return 1-np.linalg.eigvalsh(w@np.cov((y-p).T)@w.T)[-1]


def read(x,y):
    def tensor(a):
        return torch.as_tensor(a,device="cuda",dtype=torch.float64)
    def z(a):
        return (a-a.mean(0))/a.std(0)
    x=tensor(z(x))
    y=z(y)
    target=tensor(y)
    pred=torch.empty_like(target)
    gamma=tensor([.003,.01,.03,.1,.3,1.])
    alpha=tensor([.001,.01,.1,1.])
    kernel=torch.exp(-gamma[:,None,None]*torch.cdist(x,x).square()[None])
    for hold in np.array_split(np.random.RandomState(0).permutation(len(x)),5):
        a=np.setdiff1d(np.arange(len(x)),hold)
        scores=[]
        for block in np.array_split(a,3):
            tr=np.setdiff1d(a,block)
            k=kernel[:,tr][:,:,tr]
            mat=k[None]+alpha[:,None,None,None]*torch.eye(len(tr),device="cuda",dtype=ytype())
            chol,status=torch.linalg.cholesky_ex(mat)
            assert not status.any()
            coef=torch.cholesky_solve(target[tr].expand(4,6,-1,-1),chol)
            val=kernel[:,block][:,:,tr]@coef
            err=(target[block]-val).square().sum(2)
            scores.append((1-err/((target[block]-target[block].mean(0))**2).sum(0)).mean(2))
        i,j=divmod(torch.stack(scores).mean(0).argmax().item(),6)
        k=kernel[j][a][:,a]
        k.diagonal().add_(alpha[i])
        pred[hold]=kernel[j][hold][:,a]@torch.cholesky_solve(target[a],torch.linalg.cholesky(k))
    p=pred.cpu().numpy()
    return dict(r2=(1-((p-y)**2).mean(0)).tolist(),weakest=min(spectrum(y,p),spectrum(y[:,1:3],p[:,1:3])))


def ytype():
    return torch.float64


def main():
    freeze_check()
    configure()
    previous = {}
    with (S.parent/"stage373/by_model.csv").open() as f:
        scores={r["name"]:float(r["weakest"]) for r in csv.DictReader(f)}
    for filename in ("per_factor.csv","extra_factors.csv"):
        with (S.parent/"stage373"/filename).open() as f:
            for r in csv.DictReader(f):
                previous.setdefault(r["name"],[]).append(float(r["burden"]))
    result={}
    for g,i,n,f,b,_ in roster():
        if b!="main" or (n in previous and n not in ("plain_6","tau1_42")):
            continue
        with np.load(OLD.parent/(f.name+".npz")) as a:
            assert json.loads(str(a["meta"]))["content_factor_names"][2]=="burden"
            val=[read(a[k].astype(float),a["z_own"].astype(float)) for k in ("emb_view1","emb_view2")]
        if n in previous:
            np.testing.assert_allclose(previous[n],[q["r2"][2] for q in val],rtol=0,atol=1e-6)
        gap=abs(min(v["weakest"] for v in val)-scores[n])
        assert gap<1e-5,(n,gap)
        result[n]=val
        if len(result)%10==1:
            print("Verified",len(result),n,flush=True)
    assert len(set(result)|set(previous))==100
    print("max |gap|",max(abs(min(v["weakest"] for v in a)-scores[n]) for n,a in result.items()))
    (S/"individual.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()

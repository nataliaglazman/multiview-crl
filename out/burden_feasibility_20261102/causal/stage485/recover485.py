"""Exploratory recovery after the main results. The 11 measured components are never fed back."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import solve

import design485 as d
import score485 as s


def transform(train,q):
    """Common linear map learned without labels. Row vectors multiply it on the right."""
    p=np.eye(q.shape[0])-q@q.T
    rows=train.reshape(-1,len(p))
    x=rows@p
    y=rows@q
    b=solve(x.T@x/len(x)+.1*np.eye(len(p)), x.T@y/len(x), assume_a="pos")
    t=p+(p@b)@q.T
    np.testing.assert_allclose(q.T@t,0,atol=1e-10)
    np.testing.assert_allclose(t@p,p,atol=1e-10)
    np.testing.assert_allclose(t@t,t,atol=1e-10)
    return [np.eye(len(p)),p,t]


def changes(a,ref,ts):
    vals=[]
    for t in ts:
        scores=[]
        for x,z in zip(a,ref):
            scores.append(((x@t)**2).sum(-1).mean(-1)/(2*(z@t).var(0).sum()))
        vals.append(np.mean(scores,axis=0))
    return np.stack(vals)


def reproduce_geometry(z,y,h,w,q,record):
    # Independent cross-sample product via two rectangular Gram matrices.
    for a,label in zip(np.split(y,2,axis=1),["association","independent_association"]):
        def cross(x):
            return (x[h]-x[h].mean(0))@(x[~h]-x[~h].mean(0)).T
        ky=cross(a*np.sqrt(w))
        fraction=np.sum(ky*sum(cross(view@q) for view in z))/np.sum(ky*sum(cross(view) for view in z))
        np.testing.assert_allclose(record[label],fraction,atol=1e-7)


def run(model,ctx,x,b,pub,rows):
    h,y,w,folds,power=ctx
    sd=x[:,~h].std(1,keepdims=True)
    z=(x-x[:,~h].mean(1,keepdims=True))/sd
    delta=(b-x)/sd
    train,ref=z[:,~h],z[:,h]
    raw,reps=d.differences([a/t for a,t in zip(pub,sd)],rows)
    results={k:np.full((3,a.shape[1]),np.nan) for k,a in raw.items()}
    def basis(a,m):
        return d.fixed(a,m,delta[:,~h])[d.PRIMARY][0]
    for a,m,sel in d.split_volunteers(raw,reps):
        t=transform(train,basis(a,m))
        for k,idx in sel.items():
            if idx.any():
                results[k][:,idx]=changes(raw[k][:,idx],ref,t)
    q=basis(raw["scanner"],raw["motion"])
    ts=transform(train,q)
    prior=json.loads((d.HERE/f"{model}.json").read_text())["scores"]
    reproduce_geometry(z,y,h,w["all"],q,prior[d.PRIMARY]["geometry"])
    results["contrast"]=changes(delta[:,h,None,:],ref,ts)
    scores=[{k:s.weights(a.shape[1])@a[j] for k,a in results.items()} for j in range(3)]
    for j,t in enumerate(ts):
        clean=z@t
        vals=s.direct(clean[:,h])
        r=np.mean([np.corrcoef(a,b)[0,1] for a,b in zip(*clean[:,h].transpose(0,2,1))])
        np.testing.assert_allclose(vals["correlation"][0],r,atol=1e-8)
        scores[j].update(vals)
        scores[j].update(s.anatomy(np.hstack(clean),ctx))
        if j<2:
            check=prior[["intact",d.PRIMARY][j]]["measurements"]
            for k,u in scores[j].items():
                np.testing.assert_allclose(s.interval(u),check[k]["value"],atol=.0001,rtol=0)
        print(model,["intact","removed","reconstructed"][j],"checked",flush=True)
    out={}
    for k,a in scores[2].items():
        out[k]=dict(result=s.interval(a),minus_intact=s.interval(a-scores[0][k]),
                    minus_removal=s.interval(a-scores[1][k]))
    before=ref@q
    residual=before-ref@ts[2]@q
    for label,idx in [("t1",[0]),("flair",[1]),("both",[0,1])]:
        base=np.square(before[idx]).sum((0,2))
        error=np.square(residual[idx]).sum((0,2))
        weights=s.weights(len(base))
        out["discarded_energy_"+label]=s.interval(1-weights@error/(weights@base))
    return out


if __name__=="__main__":
    ctx,clean,changed,pub,rows=d.inputs(Path(sys.argv[1]),"cuda")
    result={}
    for j,model in enumerate(d.A.MODELS):
        result[model]=run(model,ctx,clean[j],changed[j],[a[j] for a in pub],rows)
    (d.HERE/"recovery.json").write_text(json.dumps(result,indent=1,allow_nan=False)+"\n")
    print("DONE")

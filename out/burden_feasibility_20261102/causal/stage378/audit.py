"""Independent recounts and one complete NumPy/SciPy re-fit of the primary score."""
import csv
import json
from collections import defaultdict

import numpy as np
from scipy.linalg import solve, eigh, svd
from scipy.spatial.distance import cdist

from inventory import S, roster, OLD, digest


def reference(code, target, n=2000):
    def z(a):
        return (a-a[:n].mean(0))/a[:n].std(0)
    x = z(code)
    y = z(target)
    pred = np.zeros_like(y)
    def kernel(a,b):
        return np.exp(-.5*cdist(a,b,"sqeuclidean")/a.shape[1])
    folds = list(np.array_split(np.random.RandomState(1).permutation(n),5))
    for hold in folds+[np.arange(n,len(code))]:
        fit = np.setdiff1d(np.arange(n),hold)
        d = np.c_[np.ones(len(code)),x]
        beta = np.linalg.lstsq(d[fit],y[fit],rcond=None)[0]
        k = kernel(x[fit],x[fit]) + .01*np.eye(len(fit))
        a = solve(k,y[fit]-d[fit]@beta,assume_a="pos")
        pred[hold] = d[hold]@beta + kernel(x[hold],x[fit])@a
    left,right = np.hsplit(y-pred,2)
    def root(v):
        c = np.cov(v[:n].T)
        s,u = eigh(c+np.eye(c.shape[0])*np.mean(c.diagonal())*.1)
        return u @ np.diag(1/np.sqrt(s)) @ u.T
    a,b = root(left),root(right)
    k = np.cov(left[:n].T,right[:n].T)[:64,64:]
    u,_,vt = svd(a@k@b,full_matrices=False)
    return float(np.corrcoef(left[n:]@a@u[:,0],right[n:]@b@vt[0])[0,1])


def main():
    with (S/"by_model.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(set(r["name"] for r in rows)) == 130
    m = json.loads((S/"manifest.json").read_text())
    assert digest(S/"scores_before_join.csv")==m["frozen"]
    tab = json.loads((S/"results.json").read_text())["by_group"]
    original = json.loads((OLD/"outcomes.json").read_text())
    with (OLD/"extra_by_model.csv").open() as f:
        for row in csv.DictReader(f):
            original[row["name"]] = json.loads((OLD/"grade_cache"/(row["name"]+".json")).read_text())
    assert len(original) == 100
    sets = defaultdict(list)
    for row in rows:
        name = row["name"]
        sets[row["group"]].append(row)
        sets["main" if name in original else "challenge"].append(row)
        if name in original:
            assert original[name]["complete"] == bool(int(row["complete"]))
        else:
            assert (min(float(row[k]) for k in ("spot_t1","spot_flair"))>=.4) == bool(int(row["complete"]))
        with np.load(S/"blind"/(name+".npz")) as a:
            for k in ("scan","backbone","separate"):
                val = max(np.corrcoef(arr.T)[0,1] for arr in a[k][:,:,0].transpose(1,0,2))
                assert abs(val-float(row[k])) < 1e-10
            scaled = max(np.cov(v[:,0,:].T,ddof=0)[0,1]/v[:,1,:].std(0).prod() for v in a["scaled"].transpose(1,0,2,3))
            assert abs(scaled-float(row["scaled"])) < 1e-10
    for group,subset in sets.items():
        y = np.array([int(r["complete"])==0 for r in subset])
        for method in ("scan","volume","backbone","scaled","separate"):
            table = tab[group][method]
            v = np.array([float(r["fraction"] if method=="volume" else r[method]) for r in subset])
            if method=="volume":
                v *= -1
            pos = v > (-.10 if method=="volume" else .50)
            assert (int((pos&y).sum()),int((pos&~y).sum()))==(table["caught"],table["false_alarms"])
            if y.any() and not y.all():
                d = v[y,None]-v[None,~y]
                assert abs(((d>0)+.5*(d==0)).mean()-table["auc"])<1e-10
    print("Rechecked 130 scores, flags, group totals and paired rankings.")
    # Descriptive sensitivity check. The original recipe ran on two types of hardware.
    runs = sets["main"]
    pairs = [(a, b) for a in runs for b in runs
             if a["complete"] == "0" and b["complete"] == "1" and a["group"] == b["group"]]
    comparison = json.loads((S/"results.json").read_text())["comparison"]
    for same_machine in (False, True):
        def machine(r):
            return r["group"] == "recipe" and 6 <= int(r["seed"]) <= 15
        subset = [(a,b) for a,b in pairs if not same_machine or machine(a) == machine(b)]
        for k in ("fraction", "separate"):
            margin = np.array([float(a[k])-float(b[k]) for a,b in subset])
            if k == "fraction":
                margin *= -1
            wins = (margin > 0).sum() + .5*(margin == 0).sum()
            if not same_machine:
                c = comparison["volume" if k == "fraction" else k]
                assert wins == c["within_wins"] and len(subset) == c["within_pairs"]
            print(k, "same hardware required", same_machine, wins, "of", len(subset))
    g,i,n,_,_,f=next(roster())
    with np.load(S/"images_main.npz") as z, np.load(f) as a:
        target = np.concatenate([z["train"],z["test"]],axis=1).transpose(1,0,2).reshape(3000,-1).astype(float)
        code = np.concatenate([a["code_train"],a["code_test"]],axis=1).astype(float)
    expected = next(r for r in rows if r["name"]==n)
    check = [reference(x,target) for x in code]
    err = max(abs(float(expected[k])-v) for k,v in zip(("from_t1","from_flair"),check))
    print(n,"independent two-way refit maximum error",err)
    assert err < 1e-6


if __name__ == "__main__":
    main()

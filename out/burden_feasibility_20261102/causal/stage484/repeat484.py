"""Additional checks after the first reading, specified in NOTES.md on 31 Dec."""
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.linalg import svdvals
from scipy.special import digamma

import analysis484 as a


def check_entropy(clean, r):
    frames = np.random.default_rng(1484)
    for _ in range(100):
        frames.permutation(272)
    basis = np.linalg.qr(frames.normal(size=(256,512,4)))[0]
    for i,m in enumerate(a.MODELS):
        for v,view in enumerate(a.VIEWS):
            val = r["entropy"][view][m]
            z = clean[i,v]
            x = (z-z.mean(0))/np.sqrt(z.var(0))
            lam = svdvals(x)**2
            lam /= lam.sum()
            bits = -lam@np.log2(lam)
            np.testing.assert_allclose(bits,val["spectrum"]["bits"],atol=1e-8)
            h = []
            for b in basis:
                distances = squareform(pdist(x@b))
                rad = np.partition(distances,5,axis=1)[:,5]
                h.append(np.log2((np.pi**2/2)*rad**4).mean()+
                         (digamma(len(z))-digamma(5))/np.log(2))
            np.testing.assert_allclose(np.mean(h),val["projected_bits"],atol=1e-8)


def changes(public, repeats, clean):
    data = [{} for _ in range(2)]
    for v,view in enumerate(a.VIEWS):
        keep = [row for row in public if row["view"]==view]
        for i,row in enumerate(keep):
            if row["set"]!="A":
                continue
            k = (row["subject"],row["condition"],row["repeat"])
            data[v][k] = repeats[v][:,i]/clean[:,v].std(1)
    assert set(data[0])==set(data[1])
    between, within, matched = [],[],[]
    for who in sorted({k[0] for k in data[0]}):
        first = sorted(k for k in data[0] if k[0]==who and k[2]=="1")
        visit = [k for k in data[0] if k[0]==who and k[2]!="1"]
        def score(keys):
            assert len(keys)==6
            out = []
            for p,q in combinations(keys,2):
                t,f = [x[p]-x[q] for x in data]
                out.append(np.stack([np.mean(t*t+f*f,1)/4, np.mean((t+f)**2,1)/8,
                                     np.mean((t-f)**2,1)/8]))
            return np.mean(out,0)
        between.append(score(first))
        if visit:
            assert len(set(k[1] for k in visit))==1
            within.append(score(visit+[(who,visit[0][1],"1")]))
            matched.append(between[-1])
    assert (len(between),len(within))==(20,9)
    b,w,m = [np.stack(t,axis=-1) for t in (between,within,matched)]
    return {"scanner":b,"repeat":w,"scanner_same_nine":m,"excess_same_nine":m-w}


def main():
    r = json.loads((a.HERE/"results.json").read_text())
    clean, _, repeats, public, _ = a.encode(Path(sys.argv[1]),"cuda")
    check_entropy(clean,r)
    out = {}
    for key,x in changes(public,repeats,clean).items():
        np.testing.assert_allclose(x[0],x[1]+x[2],atol=1e-12)
        out[key] = {h:a.paired(y) for h,y in zip(("total","together","opposite"),x)}
        if key in ("scanner","repeat"):
            for m in a.MODELS:
                np.testing.assert_allclose(out[key]["total"][m],
                                           r["conditions"][key]["standard"][m],atol=1e-6)
    # MR-ART strong vs still, using distances in standardised units.
    t = [(row["subject"],row["condition"]) for row in public if row["view"]=="t1"]
    for kind,condition in (("motion","headmotion2"),("less_motion","headmotion1")):
        diff = np.stack([repeats[0][:,j]-repeats[0][:,t.index((p,"standard"))]
                         for j,(p,task) in enumerate(t) if task==condition],axis=1)
        z = (diff**2/clean[:,0].var(1,keepdims=True)).sum(2)/1024
        for m in a.MODELS:
            np.testing.assert_allclose(a.paired(z)[m],r["conditions"][kind]["standard"][m],atol=1e-6)
    (a.HERE/"repeat.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print("Entropy and rescan checks agree. DONE")


if __name__=="__main__":
    main()

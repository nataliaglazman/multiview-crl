"""Stage 484. Only aggregate summaries are written. See RULES.md."""
import argparse
from collections import defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import eigvalsh, solve
from scipy.spatial import cKDTree
from scipy.special import digamma, entr, gammaln

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent/f"stage{i}") for i in (439, 483, 420, 384)]
import score439 as scans
import score483 as agreement
import style420

MODELS = ("original", "agnostic")
VIEWS = ("t1", "flair")
CHECKSUMS = ("c27c11ac6f3622a80695cd384ec371691faf3b5f675fe608cbfa6e3d381b38cc",
             "df085a0c69e0b2f391ef449ff08cbfd83167a91d681d46fe7d743495774323e0")


def require(ok, why):
    if not ok:
        raise ValueError(why)


def network(state, view):
    """The FlatEncoder.net layers of stage476/warm.py, without trainer imports."""
    from torch import nn
    layers = []
    for i, j in ((1,16), (16,32), (32,64), (64,64)):
        layers.extend((nn.Conv3d(i,j,4,stride=2,padding=1), nn.GELU()))
    net = nn.Sequential(*layers, nn.Flatten(), nn.Linear(64*6**3,512))
    pre = "encoder.net." if view == "t1" else "encoder_v1.net."
    net.load_state_dict({k[len(pre):]:v for k,v in state.items() if k.startswith(pre)}, strict=True)
    return net.eval()


def encode(weight_path, device):
    import torch
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    states = []
    for path, digest in zip([scans.R/"nets/contrastive_42.pt", weight_path], CHECKSUMS):
        require(sha256(path.read_bytes()).hexdigest()==digest, "unexpected checkpoint")
        state = torch.load(path, map_location="cpu", weights_only=True)
        require(state["step"]==20000, "checkpoint step")
        states.append(state["model"])
    people, ix, public = scans.scans()
    ix = ix[people["held"]]
    require(len(ix)==len(set(ix))==272 and len(public)==766, "input counts")
    power = np.random.default_rng(484).uniform(-.3,.3,(2,len(ix)))
    clean, changed, repeats = [], [], []
    with torch.inference_mode():
        for v, view in enumerate(VIEWS):
            nets = [network(s, view).to(device) for s in states]
            bank = np.load(scans.L/f"scan_{view}.npy", mmap_mode="r")
            files = [r["file"] for r in public if r["view"]==view]
            def run(x):
                y = np.stack([m(x).cpu().numpy() for m in nets]).astype(float)
                require(y.shape==(2,len(x),512) and np.isfinite(y).all(), "bad codes")
                return y
            a,b,c = [],[],[]
            for i in range(0,len(ix),16):
                q = slice(i,i+16)
                x = torch.as_tensor(bank[ix[q]].astype(np.float32), device=device)[:,None]
                a.append(run(x))
                b.append(run(style420.curve(x,np.exp(power[v,q]))))
            for i in range(0,len(files),16):
                x = np.stack([np.load(f)["x"].astype(np.float32) for f in files[i:i+16]])
                c.append(run(torch.as_tensor(x,device=device)[:,None]))
            clean.append(np.concatenate(a,axis=1))
            changed.append(np.concatenate(b,axis=1))
            repeats.append(np.concatenate(c,axis=1))
            print(view, "encoded", len(ix), "held-out people and",len(files),"repeat-study scans",flush=True)
    return np.stack(clean,axis=1), np.stack(changed,axis=1), repeats, public, power


def scaled(x):
    return (x-x.mean(-2,keepdims=True))/x.std(-2,keepdims=True)


def spectrum(x):
    x = x-x.mean(0)
    eig = np.maximum(eigvalsh(x@x.T,driver="evd"),0)
    p = eig/eig.sum()
    bits = float(entr(p).sum()/np.log(2))
    return dict(bits=bits, effective_rank=2**bits, rank90=int(np.searchsorted(np.cumsum(p[::-1]),.9))+1)


def continuous(x, k=5):
    """Nearest-neighbour differential entropy in bits using radii, not diameters."""
    n,d = x.shape
    rad = cKDTree(x).query(x, k=[k+1])[0][:,0]
    logvolume = d/2*np.log(np.pi)-gammaln(d/2+1)
    return (digamma(n)-digamma(k)+logvolume+d*np.log(rad).mean()) / np.log(2)


def signs(z, sets):
    x = (z>np.median(z,axis=0)).astype(int)
    codes = x[:,sets] @ (1 << np.arange(sets.shape[1]))
    freqs = np.stack([np.bincount(y,minlength=2**sets.shape[1]) for y in codes.T])/len(z)
    return float(entr(freqs).sum(1).mean()/np.log(2))


def entropy(clean):
    rng = np.random.default_rng(1484)
    n,d = clean.shape[-2:]
    halves = [rng.permutation(n)[:n//2] for _ in range(100)]
    frames = np.linalg.qr(rng.normal(size=(256,d,4)))[0]
    sets = np.stack([rng.choice(d,5,replace=False) for _ in range(512)])
    out = {}
    for v,view in enumerate(VIEWS):
        values, half = {}, []
        for name, x in zip(MODELS,clean[:,v]):
            z = scaled(x)
            unit = z/np.linalg.norm(z,axis=1,keepdims=True)
            values[name] = dict(spectrum=spectrum(z),cosine_spectrum=spectrum(unit),
                                projected_bits=float(np.mean([continuous(z@a) for a in frames])),
                                sign_bits=signs(z,sets))
            half.append([spectrum(scaled(x[q]))["bits"] for q in halves])
        wins = int(np.sum(np.subtract(half[1],half[0])>0))
        out[view] = dict(**values,half_wins=wins)
    out["broader"] = all(out[v]["half_wins"]>=95 and out[v]["agnostic"]["spectrum"]["bits"]>
                         out[v]["original"]["spectrum"]["bits"] for v in VIEWS)
    return out


def paired(x):
    """Two model rows. Reuse volunteer draws across models."""
    require(x.shape[0]==2 and np.isfinite(x).all(),"pair shape")
    n = x.shape[1]
    w = np.random.default_rng([484,n]).multinomial(n,np.ones(n)/n,5000)
    y = np.column_stack([x.mean(1),x@w.T/n])
    def interval(z):
        return [float(z[0]),*np.percentile(z[1:],[2.5,97.5]).tolist()]
    result = dict(n=n,original=interval(y[0]),agnostic=interval(y[1]),delta=interval(y[1]-y[0]))
    if y[0].min()>0:
        result["ratio"] = interval(y[1]/y[0])
    return result


def grouping(rows,view):
    at = scans.index(rows,view)
    require(len(at)==sum(r["view"]==view for r in rows), "duplicate rescan")
    people = sorted({k[1] for k in at if k[0]=="A"})
    scanners = [sorted(k[2] for k in at if k[:2]==("A",p) and k[3]=="1") for p in people]
    common = sorted(set.intersection(*map(set,scanners)))
    require(len(common)==4 and len(people)==20 and all(len(s)==6 for s in scanners), "scanner design")
    all_scans = np.array([[at["A",p,s,"1"] for s in ss] for p,ss in zip(people,scanners)])
    four = np.array([[at["A",p,s,"1"] for s in common] for p in people])
    by_site = defaultdict(list)
    visits = []
    for p, ss in zip(people,scanners):
        for s in ss:
            by_site[s].append(at["A",p,s,"1"])
            if ("A",p,s,"2") in at:
                visits.append([at["A",p,s,str(i)] for i in range(1,7)])
    require(len(visits)==9, "repeat design")
    groups = dict(scanner=(all_scans,list(by_site.values()),four),
                  repeat=(np.array(visits),list(by_site.values()),None))
    if view=="t1":
        for key,task,n in (("motion","headmotion2",147),("less_motion","headmotion1",141)):
            ids = sorted(k[1] for k in at if k[0]=="B" and k[2:]==(task,"1") and
                         ("B",k[1],"standard","1") in at)
            require(len(ids)==n,"motion count")
            q = np.array([[at["B",p,s,"1"] for s in ("standard",task)] for p in ids])
            groups[key] = (q,[q[:,0]],q if key=="motion" else None)
    return groups


def shifts(x,ref,idx,controls):
    """All distinct pairs per person, independently checked by the scatter identity."""
    q = x[idx]
    sq = np.stack([((q[:,i]-q[:,j])**2) for i,j in combinations(range(q.shape[1]),2)]).mean(0)
    np.testing.assert_allclose(sq, 2*q.var(1,ddof=1), atol=1e-10)
    sd2 = ref.var(0)
    base = (sq/sd2).mean(1)/2
    same = np.mean([(x[ix].var(0,ddof=1)/sd2).mean() for ix in controls])
    return dict(standard=base, raw=sq.sum(1)/(2*sd2.sum()), cohort=base/same)


def decode(x):
    """All conditions of one volunteer go in the same fold."""
    n,c,d = x.shape
    correct = np.empty((n,c),float)
    for test in np.array_split(np.random.default_rng(484).permutation(n),5):
        train = np.setdiff1d(np.arange(n),test)
        a = x[train].reshape(-1,d)
        t = x[test].reshape(-1,d)-a.mean(0)
        a = a-a.mean(0)
        y = np.tile(np.eye(c)-1/c,(len(train),1))
        k = a@a.T
        w = solve(k+k.trace()/len(y)*np.eye(len(y)),y,assume_a="pos")
        guess = (t@a.T@w).argmax(1).reshape(-1,c)
        correct[test] = (guess==np.arange(c))
    return correct.mean(1)


def brightness(x,y):
    miss,base = np.empty_like(y),np.empty_like(y)
    for test in np.array_split(np.random.default_rng(484).permutation(len(y)),5):
        fit = np.setdiff1d(np.arange(len(y)),test)
        z = (x-x[fit].mean(0))/x[fit].std(0)
        pred = agreement.fit_kernel(z[fit]@z[fit].T,z[test]@z[fit].T,y[fit,None])[0][:,0]
        miss[test],base[test] = y[test]-pred,y[test]-y[fit].mean()
    return float(1-miss@miss/(base@base))


def analyse(clean, changed, repeats, public, power):
    earlier = json.loads((HERE.parent/"stage483/back/results.json").read_text())
    corr = (scaled(clean[:,0])*scaled(clean[:,1])).mean((1,2))
    for name,r in zip(MODELS,corr):
        require(abs(r-earlier[name]["direct"]["coordinate_mean"])<.002, "coordinate correlation")
    distances, accuracies, contrast = {}, {}, {}
    for v,view in enumerate(VIEWS):
        ref = clean[:,v]
        for condition,(idx,controls,task) in grouping(public,view).items():
            rows = [shifts(x,a,idx,controls) for x,a in zip(repeats[v],ref)]
            distances.setdefault(condition,{})[view] = {k:np.stack([r[k] for r in rows]) for k in rows[0]}
            if task is not None:
                # Scaling is external to both volunteer studies.
                acc = np.stack([decode(x[task]/a.std(0)) for x,a in zip(repeats[v],ref)])
                accuracies.setdefault(condition,{})[view] = acc
        change = np.mean(((changed[:,v]-ref)/ref.std(1,keepdims=True))**2,axis=2)/2
        contrast[view] = dict(shift=paired(change),power_r2={
            name:brightness(x,power[v]) for name,x in zip(MODELS,changed[:,v])})
    results = {}
    for condition,views in distances.items():
        # Person order shared across views by sorted volunteer keys.
        means = {k:paired(np.mean([part[k] for part in views.values()],axis=0))
                 for k in ("standard","raw","cohort")}
        _,lo,hi = means["standard"]["delta"]
        delta = [means[k]["delta"][0] for k in ("raw","cohort")]
        word = "higher" if lo>0 and min(delta)>0 else "lower" if hi<0 and max(delta)<0 else "unresolved"
        results[condition] = dict(**means, direction=word, per_view={k:paired(q["standard"]) for k,q in views.items()})
    for name,base in (("scanner",.15472622492120286),("motion",.23533426462545956)):
        require(abs(results[name]["standard"]["original"][0]-base)<.002, name+" original rescan check")
    print("reference correlations and original rescan shifts reproduced",flush=True)
    return dict(conditions=results, correlation=dict(zip(MODELS,corr.tolist())), entropy=entropy(clean),
                decoding={k:{view:paired(a) for view,a in r.items()} for k,r in accuracies.items()},
                contrast=contrast, checksums=CHECKSUMS)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("weights",type=Path)
    p.add_argument("--device",default="cuda")
    args = p.parse_args()
    result = analyse(*encode(args.weights,args.device))
    (HERE/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print("DONE",flush=True)


if __name__=="__main__":
    main()

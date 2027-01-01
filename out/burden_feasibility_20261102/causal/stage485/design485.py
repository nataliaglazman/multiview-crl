"""Stage 485. Inputs, scan changes and fixed projections. Nothing per person is saved."""
from pathlib import Path
import sys
from hashlib import sha256

import numpy as np
from scipy.linalg import svd, eigh

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent/f"stage{s}") for s in (473,484,483)]
import nonlinear473 as N
import analysis484 as A

require = A.require
PRIMARY = "joint8"
RANDOM = ("random","matched")
REPS = 32
HEAVY = 4
SWEEP = (0,1,2,4,8,16)


def inputs(agnostic, device):
    """Match the held-out intensities exactly to stage 484. Change the training scans independently."""
    import torch
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    h, y, w, folds, at, rows = N.D.people()
    require(len(set(at))==982 and h.sum()==272 and len(rows)==766,"sample size")
    require(np.array_equal(np.sort(np.concatenate([b for _,b in folds])),np.arange(len(h))),"folds")
    for fit,test in folds:
        require(not np.intersect1d(fit,test).size,"fit overlap")
    states = []
    for path, digest in zip([A.scans.R/"nets/contrastive_42.pt", agnostic], A.CHECKSUMS):
        require(sha256(path.read_bytes()).hexdigest()==digest,"checkpoint")
        state = torch.load(path, map_location="cpu", weights_only=True)
        require(state["step"]==20000, "step")
        states.append(state["model"])
    power = np.zeros((2,len(h)))
    for mask,seed in [(h,484),(~h,485)]:
        power[:,mask] = np.random.default_rng(seed).uniform(-.3,.3,(2,mask.sum()))
    clean, altered, public = [],[],[]
    with torch.inference_mode():
        for v,view in enumerate(A.VIEWS):
            bank = np.load(A.scans.L/f"scan_{view}.npy",mmap_mode="r")
            files = [r["file"] for r in rows if r["view"]==view]
            nets = [A.network(s,view).to(device) for s in states]
            def run(x):
                z = np.stack([m(x).cpu().numpy() for m in nets]).astype(float)
                require(z.shape==(2,len(x),512) and np.isfinite(z).all(),"code shape or values")
                return z
            a,b,c=[],[],[]
            for i in range(0,len(at),16):
                sl=slice(i,i+16)
                x = torch.as_tensor(bank[at[sl]].astype(np.float32),device=device)[:,None]
                a.append(run(x))
                b.append(run(A.style420.curve(x,np.exp(power[v,sl]))))
            for i in range(0,len(files),16):
                x = np.stack([np.load(f)["x"].astype(np.float32) for f in files[i:i+16]])
                c.append(run(torch.as_tensor(x,device=device)[:,None]))
            clean.append(np.concatenate(a,axis=1))
            altered.append(np.concatenate(b,axis=1))
            public.append(np.concatenate(c,axis=1))
            print(view,"encoded",len(h),len(files),flush=True)
    return (h,y,w,folds,power), np.stack(clean,1),np.stack(altered,1),public,rows


def differences(public,rows):
    """Scanner and same-scanner visits in both views. Keep the original volunteer index."""
    blocks = {}
    for v,view in enumerate(A.VIEWS):
        data = {}
        for i,r in enumerate(r for r in rows if r["view"]==view):
            data[r["set"],r["subject"],r["condition"],r["repeat"]] = public[v][i]
        who = sorted({k[1] for k in data if k[0]=="A"})
        groups = [sorted(k for k in data if k[:2]==("A",p) and k[3]=="1") for p in who]
        again = [sorted(k for k in data if k[:2]==("A",p) and k[3]!="1") for p in who]
        repeats = np.array([i for i,g in enumerate(again) if g])
        require(len(who)==20 and all(len(x)==6 for x in groups) and len(repeats)==9,"scanner design")
        require(all(len(again[i])==5 and len({k[2] for k in again[i]})==1 for i in repeats),"sessions")
        if v==0:
            refs = (groups,again)
        else:
            require(refs==(groups,again),"unpaired scanner visits")
        for label,keys in [("scanner",groups),("repeat",[again[i]+[again[i][0][:3]+("1",)] for i in repeats])]:
            a = np.array([[data[k] for k in g] for g in keys])
            i,j = np.triu_indices(6,1)
            blocks.setdefault(label,[]).append(a[:,j]-a[:,i])
        if v==0:
            ids = sorted(k[1] for k in data if k[0]=="B" and k[2:]==("headmotion2","1"))
            require(len(ids)==147,"motion design")
            blocks["motion"] = [np.stack([data["B",p,"headmotion2","1"]-data["B",p,"standard","1"]
                                          for p in ids])[:,None,:]]
    return {k:np.stack(v) for k,v in blocks.items()},repeats


def top(x,k):
    x=x.reshape(-1,x.shape[-1])
    _,s,t=svd(x,full_matrices=False,check_finite=True,lapack_driver="gesvd")
    require(s[k-1]>s[0]*1e-10,"not enough independent changes")
    return t[:k].T


def joined(*mats):
    q,r = np.linalg.qr(np.column_stack(mats))
    require(np.min(abs(r.diagonal()))>1e-8,"dependent directions")
    return q


def fixed(scanner,motion,curve):
    """No anatomical targets enter this function."""
    s = top(scanner,max(SWEEP))
    m = top(motion,1)
    c = [top(x,1) for x in curve]
    arms={}
    def both(label,q):
        arms[label]=(q,q)
    both("intact",s[:,:0])
    for k in SWEEP:
        both("joint"+str(k),joined(s[:,:k],m,*c))
    both("scanner",s[:,:8])
    both("motion",m)
    both("contrast",joined(*c))
    both("difference",joined(top(scanner[0]-scanner[1],8),m,*c))
    arms["separate"]=(joined(top(scanner[0],8),m,c[0]),joined(top(scanner[1],8),c[1]))
    require(arms[PRIMARY][0].shape[1]==11,"rank")
    return arms


def axes(train):
    t = train.reshape(-1,train.shape[-1])
    return eigh(t.T@t,driver="evd")[1]


def controls(q,pc,train,n=REPS):
    """Common random controls, either ordinary or matched on pooled training variance."""
    target = np.square(train@q).sum()
    a=pc.T@q
    for draw in range(n):
        rng=np.random.default_rng([485,draw])
        u=np.linalg.qr(rng.normal(size=q.shape))[0]
        yield "random",draw,(u,u)
        v=pc@(a*rng.choice([-1.,1.],size=(len(a),1)))
        require(np.isclose(np.square(train@v).sum(),target,rtol=1e-9),"unmatched variance")
        yield "matched",draw,(v,v)


def remove(z,q):
    return z-(z@q)@q.T


def project(z,qs):
    return np.stack([remove(a,b) for a,b in zip(z,qs)])


def folds_of(n):
    order=np.random.default_rng([485,n,33]).permutation(n)
    f=np.empty(n,int)
    f[order]=np.arange(n)%5
    return f


def split_volunteers(d,repeats):
    f,g = folds_of(d["scanner"].shape[1]),folds_of(d["motion"].shape[1])
    for i in range(5):
        yield d["scanner"][:,f!=i], d["motion"][:,g!=i], {"scanner":f==i,"repeat":f[repeats]==i,"motion":g==i}


def shift(d,ref,qs):
    """Mean squared change relative to ADNI spread after the same projection."""
    vals=[]
    for a,x,q in zip(d,ref,qs):
        t=x-x.mean(0)
        ss=(np.square(t).sum()-np.square(t@q).sum())/len(t)
        vals.append((np.square(a).sum(2)-np.square(a@q).sum(2)).mean(1)/(2*ss))
    return np.mean(vals,axis=0)


def rescan(d,repeats,curve,ref,pc,train):
    out={}
    for scan,motion,tests in split_volunteers(d,repeats):
        arms=fixed(scan,motion,curve)
        for key,qs in arms.items():
            for test,sel in tests.items():
                if sel.any():
                    out.setdefault((key,test),np.full(len(sel),np.nan))[sel]=shift(d[test][:,sel],ref,qs)
        for kind,j,qs in controls(arms[PRIMARY][0],pc,train):
            for test,sel in tests.items():
                if sel.any():
                    u=out.setdefault((kind,test),np.zeros((REPS,len(sel))))
                    u[j,sel]=shift(d[test][:,sel],ref,qs)
    require(all(np.isfinite(x).all() and x.min()>0 for x in out.values()),"missing rescan")
    return out

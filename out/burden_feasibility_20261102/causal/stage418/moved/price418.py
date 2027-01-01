"""Rules: ../RULES_price.md.   python price418.py adni OUT A JOBS | sim OUT JOBS"""
import json
import sys
from pathlib import Path

import numpy as np

SH = (0,.002,.005,.01,.02,.04,.08,.16)
nrm = lambda a: a/np.linalg.norm(a,axis=1,keepdims=True)
def loss(S,idx,T): q=S[idx[:,:,None],idx[:,None,:]]/T; d=np.einsum('bii->bi',q); f=lambda m,ax: m.max(ax)+np.log(np.exp(m-m.max(ax,keepdims=True)).sum(ax)); return float(((f(q,2)-d)+(f(q,1)-d)).mean()/2)
def batches(c1,c2,alike,n=32,B=400,seed=0): g=np.random.default_rng(seed); N=len(c1); z=nrm(nrm(c1)+nrm(c2)); return np.argsort(-(z@z.T)[g.integers(N,size=B)],1)[:,:n] if alike else np.stack([g.choice(N,n,False) for _ in range(B)])
def without(c,f): f=(f-f.mean())/f.std(); return c-np.outer(f,f@c/len(f))
def cost(c1,c2,u,v,f,idx,T=.1):
    a,b=without(c1,f),without(c2,f); z=lambda x:(x-x.mean())/x.std(); u,v=z(u),z(v); n1,n2=(a*a).sum(1),(b*b).sum(1); K=a.shape[1]; C=a@b.T; o=[]
    for s in SH: k=s/(1-s)*K; o.append(loss((C+k*np.outer(u,v))/np.sqrt(np.outer(n1+k*u*u,n2+k*v*v)),idx,T))
    return o[0]-min(o), 1-min(o)/o[0], SH[int(np.argmin(o))]      # cost in units of the loss, as a part of the loss, best share


def standard(train, test):
    z = (np.asarray(test, float) - np.asarray(train, float).mean(0)) / (np.asarray(train, float).std(0) + 1e-12)
    return z - z.mean(0)


def priced(c1, c2, u, v, f, alike):
    """Columns of f -> (columns, 3), the same with u and v shuffled, the loss of the whole code."""
    idx, g = batches(c1, c2, alike), np.random.default_rng(418)
    whole = loss(nrm(c1) @ nrm(c2).T, idx, .1)
    real = [cost(c1, c2, u[:, j], v[:, j], f[:, j], idx) for j in range(f.shape[1])]
    null = [cost(c1, c2, g.permutation(u[:, j]), g.permutation(v[:, j]), f[:, j], idx) for j in range(f.shape[1])]
    return np.array(real), np.array(null), whole


def adni(out, A, jobs):
    import all371 as X
    import read384 as Q
    import read420 as R
    import real_k418 as K
    from joblib import Parallel, delayed
    from scipy.stats import spearmanr

    A = Path(A)
    U, p = A / "stage418u", Q.people_of(A / "stage418u", "all")
    y = R.scaled(p)
    guess = {}
    with np.load(A / "stage418k/local/gram_scaneqN.npz") as d:
        for v, how in enumerate(("T1", "FLAIR")):
            guess[v] = R.predicted(p, d[f"all_{v}"], d[f"all_{v}_columns"], y)[p.held][:, :253]
            t = y[p.held][:, :253]
            r2 = 1 - ((t - guess[v]) ** 2).sum(0) / ((t - t.mean(0)) ** 2).sum(0)
            far = float(np.abs(r2 - (1 - np.load(A / f"stage418k/reads/scaneqN_{how}.npy")[0, :253])).max())
            print(f"{how}: the readings made here against the saved R2, farthest {far:.1e}", flush=True)
            if not far < 1e-3:
                raise SystemExit("A CHECK FAILS: other readings than the saved ones")
    f, held = y[p.held][:, :253], p.rows[p.held]
    head = "adni_n4_96_codebatch_predict0_{}c512_20k_j1p5_aeenc_scanonly_s{}_step20000.npz"
    files = {f"usual {s}": A / "stage333/exports" / head.format("", s) for s in (42, 1, 2)}
    files |= {f"L2 {s}": A / "stage418p/exports" / head.format("aimlocal418_small256w0_", s) for s in (42, 1, 2)}
    ids = np.load(A / "stage384/ids.npy").astype(str)
    codes = {}
    for n, q in files.items():
        x, who = Q.code_file(q)
        assert np.array_equal(np.concatenate(who), ids) and held.min() >= 1121 and len(held) == 272
        codes[n] = [standard(x[v][:1121], x[v][held]) for v in range(2)]
    got = dict(zip(codes, Parallel(n_jobs=jobs)(delayed(priced)(*c, guess[0], guess[1], f, True) for c in codes.values())))
    log = json.loads((A / "stage418where/result.json").read_text())["measures"]
    names = list(X.NAMES[:253])
    loud, agree = (np.array([log[n][k] for n in names]) for k in ("log loudness", "agreement"))
    kinds = {k: np.asarray(w) > 0 for k, w in K.tissue().items()}
    left = lambda k: np.load(U / f"bias/{k}_0_side.npz")
    lines, js, passed = [], {}, 0
    for n, (real, null, whole) in got.items():
        part, unit = real[:, 1], real[:, 0]
        k = ("c" if n[0] == "u" else "q") + n.split()[1]
        r2 = 1 - np.load(U / f"reads/{k}_side.npy")[0, :253]
        q = js[n] = {"loss of the whole code": whole, "middle price, part of the loss": float(np.median(part)), "middle price, units": float(np.median(unit)), "shuffled, middle": float(np.median(null[:, 1])), "shuffled, 95th": float(np.percentile(null[:, 1], 95)),
                     "above the shuffled 95th": int((part > np.percentile(null[:, 1], 95)).sum()), "best share, middle": float(np.median(real[:, 2])),
                     "below": {str(b): int((part < b).sum()) for b in (.001, .005, .01, .05)},
                     "rank correlation": {a: float(spearmanr(unit, b)[0]) for a, b in (("code's R2", r2), ("loudness", loud), ("agreement", agree))},
                     "by kind": {a: {"measures": int(w.sum()), "middle": float(np.median(part[w])), **{str(b): int((part[w] < b).sum()) for b in (.001, .005, .01, .05)}} for a, w in kinds.items()},
                     "dearest": [[names[i], float(part[i]), float(unit[i])] for i in np.argsort(-part)[:10]]}
        passed += n[0] == "u" and q["middle price, part of the loss"] < .01
        lines += ["", f"{n}: match loss {whole:.3f}; middle price {q['middle price, part of the loss']:.3%} of the loss ({q['middle price, units']:.5f}); shuffled {q['shuffled, middle']:.3%}, 95th {q['shuffled, 95th']:.3%}; {q['above the shuffled 95th']} of 253 above that; best share, middle {q['best share, middle']}",
                  "  below .1% / .5% / 1% / 5%: " + " / ".join(map(str, q["below"].values())) + "; rank correlation with " + ", ".join(f"{a} {b:+.2f}" for a, b in q["rank correlation"].items()),
                  "  " + "; ".join(f"{a} ({b['measures']}): middle {b['middle']:.2%}, below 1% {b['0.01']}" for a, b in q["by kind"].items()), "  dearest: " + ", ".join(f"{a} {b:.1%}" for a, b, _ in q["dearest"])]
    word = "HOLDS" if passed == 3 else "FAILS"
    js["PREDICTION 1"] = word
    lines.insert(0, f"PREDICTION 1 {word}: {passed} of 3 copies have a middle price below 1%")
    try:
        lines += ["", *remaining(got, left)]
    except Exception as e:   # described only; the shape of the bias files must not cost the rest
        lines += ["", f"bias left: not read ({type(e).__name__}: {str(e)[:150]})"]
    Path(out).with_suffix(".json").write_text(json.dumps(js, indent=1))
    Path(out).with_suffix(".txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nADNI DONE", flush=True)


def remaining(got, left):
    """aside418.halved's count for L2 (of the 245 measures, the middle of three runs leaves at most half of the bias), and the prices of both groups."""
    import all371 as X

    keep = np.array([X.NAMES.index(n) for n in json.loads((Path(__file__).parent / "kept245.json").read_text())])
    d, out = [left(f"q{s}") for s in (42, 1, 2)], []
    share = (np.median([x["bias"][0] for x in d], 0) / d[0]["price"][0])[keep]
    assert share.shape == (245,)
    still = share > .5
    for k in ("usual", "L2"):
        a = np.mean([got[f"{k} {s}"][0][:, 1] for s in (42, 1, 2)], 0)[keep]
        out.append(f"price in {k}: {still.sum()} of 245 measures not halved by L2, middle price {np.median(a[still]):.2%}, middle bias left {np.median(share[still]):.2f}; {(~still).sum()} halved, middle price {np.median(a[~still]):.2%}, bias left {np.median(share[~still]):.2f}")
    return out


def ridge(x, y, new):
    """law418.py's reader: straight line, penalty by leaving one training person out."""
    m, c = x.mean(0), y.mean()
    u, s, vt = np.linalg.svd(x - m, full_matrices=False)
    best = None
    for lam in s[0]**2 * np.logspace(-9, 1, 41):
        h = s**2 / (s**2 + lam)
        e = ((y - c - u @ (h * (u.T @ (y - c)))) / (1 - 1 / len(y) - (u**2) @ h)) ** 2
        if best is None or e.mean() < best[0]:
            best = e.mean(), lam
    return c + (new - m) @ (vt.T @ (s / (s**2 + best[1]) * (u.T @ (y - c))))


def one(kind, seed, step, u, v, f):
    with np.load(Path(__file__).resolve().parents[2] / f"stage413/codes/{kind}_512_{seed}_course.npz") as d:
        a, b = d[f"train_{step}"], d[f"test_{step}"]
    real, null, whole = priced(*(standard(a[i], b[i]) for i in range(2)), u, v, f, False)
    return {"loss": whole, "price": real[:, 0].tolist(), "part": real[:, 1].tolist(), "share": real[:, 2].tolist(), "shuffled": null[:, 0].tolist()}


def sim(out, jobs):
    import torch
    from joblib import Parallel, delayed

    torch.set_num_threads(4)
    D = Path(__file__).resolve().parents[3]
    sys.path[:0] = [str(D), str(D.parents[1]), str(D / "causal/stage413")]
    import causal_bundle
    import wide413

    truth, names, own = D / "bank_causal_nofield_fixedpos_s302a", *wide413.truth()
    columns, own_of, far = [0, 1, 2, 3, 5, 6, 7, 8], {}, 0.0
    for s in ("train", "test"):
        z = np.load(truth / f"{s}_zc.npy").astype(np.float64)
        seven = causal_bundle.own_noise(z, str(truth), [c for c in columns if c != 3])
        own_of[s] = np.insert(np.asarray(seven, float), 3, z[:, 3], 1)
    far = float(np.abs(own_of["test"] - own).max())
    print(f"{names}: own parts made here against the bundle's, farthest {far:.1e}", flush=True)
    if not far < 1e-4:
        raise SystemExit("A CHECK FAILS: other own parts")
    said, got = {}, {}
    for kind, bank in (("new", D / "bank_causal_nofield_fixedpos_s302a_quiet398"), ("old", truth)):
        for v in ("t1_04", "flair"):
            a, b = (np.asarray(np.load(bank / f"{s}_{v}.npy"), np.float32).reshape(k, -1) for s, k in (("train", 2000), ("test", 1000)))
            on = a.std(0) > 0
            a, b = torch.from_numpy(a[:, on]), torch.from_numpy(b[:, on])
            m = a.mean(0)
            a, b = a - m, b - m
            lam, w = torch.linalg.eigh((a @ a.T).double())
            lam, w = lam.flip(0)[:512], w.flip(1)[:, :512]
            x, new = (w * lam.sqrt()).numpy(), ((b @ a.T).double() @ (w / lam.sqrt())).numpy()
            said[kind, v] = np.column_stack([ridge(x, own_of["train"][:, j], new) for j in range(8)])
        got[f"{kind}: R2 of the readers, T1 and FLAIR"] = [[float(1 - ((own[:, j] - said[kind, v][:, j]) ** 2).mean() / own[:, j].var()) for j in range(8)] for v in ("t1_04", "flair")]
        got[f"{kind}: agreement"] = [float(np.corrcoef(said[kind, "t1_04"][:, j], said[kind, "flair"][:, j])[0, 1]) for j in range(8)]
    todo = [(k, s, step) for k, ss in (("new", (6, 7, 8, 9)), ("old", (6, 7))) for s in ss for step in range(2000, 20001, 2000)]
    for (k, s, step), r in zip(todo, Parallel(n_jobs=int(jobs))(delayed(one)(k, s, step, said[k, "t1_04"], said[k, "flair"], own) for k, s, step in todo)):
        got[f"{k} {s} {step}"] = r
    i, lines = names.index("spot"), []
    fell = [got[f"new {s} 20000"]["price"][i] <= .5 * got[f"new {s} 2000"]["price"][i] for s in (6, 7, 8, 9)]
    low = [int(np.argsort(np.argsort(got[f"new {s} 20000"]["price"]))[i]) + 1 for s in (6, 7, 8, 9)]
    got["PREDICTION 2"], got["PREDICTION 3"] = "HOLDS" if sum(fell) >= 3 else "FAILS", "HOLDS" if sum(r <= 2 for r in low) >= 3 else "FAILS"
    lines += [f"PREDICTION 2 {got['PREDICTION 2']}: the spot's price fell by half or more in {sum(fell)} of 4", f"PREDICTION 3 {got['PREDICTION 3']}: the spot's place from the lowest price at step 20,000: {low}", "factors: " + " ".join(names)]
    lines += [f"{k}: " + (" ".join(f"{x:.2f}" for x in v) if "agreement" in k else " | ".join(" ".join(f"{x:.2f}" for x in w) for w in v)) for k, v in got.items() if k[:4] in ("new:", "old:")]
    for k, s, step in todo:
        r = got[f"{k} {s} {step}"]
        lines.append(f"{'turned up' if k == 'new' else 'as drawn'} seed {s} step {step:>5}: loss {r['loss']:.4f} | price x 1000 " + " ".join(f"{1000 * x:7.2f}" for x in r["price"]) + f" | spot {r['part'][i]:.1%} of the loss, share {r['share'][i]}, shuffled {1000 * r['shuffled'][i]:.2f}")
    Path(out).with_suffix(".json").write_text(json.dumps(got, indent=1))
    Path(out).with_suffix(".txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nSIM DONE", flush=True)


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    adni(rest[0], rest[1], int(rest[2])) if what == "adni" else sim(*rest)

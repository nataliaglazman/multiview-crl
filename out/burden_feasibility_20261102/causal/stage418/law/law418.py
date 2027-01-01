"""Rules: ../RULES_law.md.   python law418.py adni A OUT | sim OUT | spot OUT"""
import json
import sys
from pathlib import Path

import numpy as np

AT = (1, 2, 3, 5, 8, 12, 16, 20, 25, 30, 40, 60, 100, 200)


def line(Z1, Z2, T=.1):
    A, B = Z1-Z1.mean(0), Z2-Z2.mean(0); C = (A.T@A + B.T@B)/(2*len(A)); w, U = np.linalg.eigh(C); o = np.argsort(w)[::-1]; w, U = np.maximum(w[o],0), U[:,o]; p = w/w.sum(); a, b = A@U, B@U
    r = (a*b).mean(0)/np.sqrt((a*a).mean(0)*(b*b).mean(0)+1e-30); m = p > .002; s, c = np.polyfit(r[m], p[m], 1)
    lo, hi = -9., 1.; rr = np.clip(r, 0, 1)
    for _ in range(100):
        mid = (lo+hi)/2; lo, hi = (mid, hi) if np.maximum(rr-mid, 0).sum() > 1/T else (lo, mid)
    return dict(in_use=1/np.sum(p**2), above=int(m.sum()), slope=s, crossing=-c/s, fit=np.corrcoef(r[m], p[m])[0,1], level_of_the_law=lo), p, r


def told(name, train, test, T=.1):
    """train, test: (2 scans, people, numbers)."""
    z = [(b - a.mean(0)) / (a.std(0) + 1e-12) for a, b in zip(np.asarray(train, float), np.asarray(test, float))]
    d, p, r = line(*z, T)
    d = {k: float(v) for k, v in d.items()}
    at = [i - 1 for i in AT if i <= len(p)]
    out = d | {"T": T, "p": [float(p[i]) for i in at], "r": [float(r[i]) for i in at], "flat numbers": int(min((np.asarray(a, float).std(0) < 1e-6).sum() for a in train))}
    print(f"{name}: slope {d['slope']:.3f}, crossing {d['crossing']:.3f}, law {d['level_of_the_law']:.3f}, fit {d['fit']:.2f}, in use {d['in_use']:.1f}, above {d['above']:.0f}\n   p " + " ".join(f"{x:.4f}" for x in out["p"]) + "\n   r " + " ".join(f"{x:.2f}" for x in out["r"]), flush=True)
    return out


def adni(A, out):
    A, head, got = Path(A), "adni_n4_96_codebatch_predict0_{}c512_20k_j1p5_{}_scanonly_s{}_step20000.npz", {}
    task = "aimlocal418_small256w0_"
    files = {f"usual {s}": A / "stage333/exports" / head.format("", "aeenc", s) for s in (42, 1, 2)}
    files |= {f"batches of 64, {s}": A / f"stage404/exports/adni_n4_96_s404_codebatch_b64_predict0_c512_20k_j1p5_aeenc_scanonly_s{s}_step20000.npz" for s in (42, 1, 2)}
    files |= {f"autoencoder {s}": A / "stage344/exports" / head.format("", "aerecon", s) for s in (42, 1, 2)}
    files |= {f"L2 {s}": A / "stage418p/exports" / head.format(task, "aeenc", s) for s in (42, 1, 2)}
    files |= {n: A / "stage418p/exports" / head.format(task + t, "aeenc", 42) for n, t in (("attempt 24", "itsmove_"), ("attempt 25", "shared_"), ("task without the match", "nomatch_"))}
    files |= {"temperature .05, trial": A / "stage404/exports/adni_n4_96_s404tune_codebatch_tau05_predict0_c512_20k_j1p5_aeenc_scanonly_s42_step20000.npz",
              "trial beside it, T .1": A / "stage404/exports/adni_n4_96_s404tune_codebatch_predict0_c512_20k_j1p5_aeenc_scanonly_s42_step20000.npz"}
    ids = np.load(A / "stage384/ids.npy").astype(str)
    with np.load(A / "stage384/local/people.npz") as d:
        held, n = d["rows"][d["held"]], int(d["n_train"])
    assert len(held) == 272 and n == 1121 and held.min() >= n
    for name, f in files.items():
        with np.load(f) as d:
            who = [d[f"ids_{s}"].astype(str) for s in ("train", "val", "test")]
            x = np.concatenate([d[f"code_{s}"] for s in ("train", "val", "test")], 1)
        T = .05 if ".05" in name else .1
        if np.array_equal(np.concatenate(who), ids):
            fit, two = np.arange(n), {"272": held, "431": np.arange(n, len(ids))}
        else:   # stage 404's trials hold a part of the training people out
            at = {q: i for i, q in enumerate(np.concatenate(who))}
            print(f"{name}: another split of the people: {[len(w) for w in who]}", flush=True)
            fit = np.arange(len(who[0]))
            two = {"its own held-out people": np.arange(len(who[0]), len(at))}
        for k, rows in two.items():
            got[f"{name} | {k}"] = told(f"{name} | {k} people", x[:, fit], x[:, rows], T)
    Path(out).write_text(json.dumps(got, indent=1))
    print("ADNI DONE", flush=True)


def sim(out):
    got, S = {}, Path(__file__).resolve().parents[2] / "stage413/codes"
    for k, c, s in [("new", 512, s) for s in (6, 7, 8, 9)] + [("old", 512, s) for s in (6, 7)] + [("new", 128, s) for s in (6, 7)]:
        with np.load(S / f"{k}_{c}_{s}_course.npz") as d:
            for step in range(2000, 20001, 2000):
                got[f"{'turned up' if k == 'new' else 'as drawn'}, {c}, seed {s}, step {step}"] = told(f"{'turned up' if k == 'new' else 'as drawn'}, {c}, seed {s}, step {step}", d[f"train_{step}"], d[f"test_{step}"])
    Path(out).write_text(json.dumps(got, indent=1))
    print("SIM DONE", flush=True)


def ridge(x, y, new):
    """Straight line, penalty by leaving one training person out. x: patterns at their own size."""
    m, c = x.mean(0), y.mean()
    u, s, vt = np.linalg.svd(x - m, full_matrices=False)
    best = None
    for lam in s[0]**2 * np.logspace(-9, 1, 41):
        h = s**2 / (s**2 + lam)
        e = ((y - c - u @ (h * (u.T @ (y - c)))) / (1 - 1 / len(y) - (u**2) @ h)) ** 2
        if best is None or e.mean() < best[0]:
            best = e.mean(), lam
    w = vt.T @ (s / (s**2 + best[1]) * (u.T @ (y - c)))
    return c + (new - m) @ w, 1 - best[0] / y.var()


def spot(out):
    import torch

    torch.set_num_threads(4)
    D = Path(__file__).resolve().parents[3]
    sys.path[:0] = [str(D), str(D.parents[1]), str(D / "causal/stage302")]
    B, got = D / "bank_causal_nofield_fixedpos_s302a_quiet398", {}
    truth = D / "bank_causal_nofield_fixedpos_s302a"
    z = {s: np.load(truth / f"{s}_zc.npy") for s in ("train", "test")}
    print("latent table", {k: v.shape for k, v in z.items()}, flush=True)
    own = {s: z[s][:, 3].astype(float) for s in z}                       # bank302.json: column 3 is the spot's own part
    whole = {s: .6 * z[s][:, 0] + .8 * z[s][:, 3] for s in z}            # and this its value
    sys.path.insert(0, str(D / "causal/stage413"))   # the test people's own part as every reading uses it
    import wide413

    n, w = wide413.truth()
    i = n.index("spot")
    far = float(np.abs(own["test"] - w[:, i]).max())
    print(f"own part made here against the bundle's: {far:.1e}", flush=True)
    assert far < 1e-4
    answers = {}
    for v in ("t1_04", "flair"):
        a, b = (np.asarray(np.load(B / f"{s}_{v}.npy"), np.float32).reshape(k, -1) for s, k in (("train", 2000), ("test", 1000)))
        on = a.std(0) > 0
        a, b = torch.from_numpy(a[:, on]), torch.from_numpy(b[:, on])
        m = a.mean(0)
        a, b = a - m, b - m
        lam, u = torch.linalg.eigh((a.double() @ a.double().T) if a.shape[1] < 60000 else (a @ a.T).double())
        lam, u = lam.flip(0)[:512], u.flip(1)[:, :512]
        x, y = (u * lam.sqrt()).numpy(), ((b @ a.T).double() @ (u / lam.sqrt())).numpy()
        for t, (tr, te) in {"whole": (whole["train"], whole["test"]), "own part": (own["train"], own["test"])}.items():
            answers[v, t], cv = ridge(x, tr.astype(float), y)
            got[f"{v}, {t}: R2 in new people, left out"] = [float(1 - ((te - answers[v, t]) ** 2).mean() / te.var()), float(cv)]
    for t in ("whole", "own part"):
        got[f"agreement, {t}"] = float(np.corrcoef(answers["t1_04", t], answers["flair", t])[0, 1])
    rng = np.random.default_rng(418)
    for t in ("whole", "own part"):
        pick = rng.integers(0, 1000, (1000, 1000))
        got[f"agreement, {t}, interval"] = np.percentile([np.corrcoef(answers["t1_04", t][q], answers["flair", t][q])[0, 1] for q in pick], [2.5, 97.5]).tolist()
    Path(out).write_text(json.dumps(got, indent=1))
    print(json.dumps(got, indent=1) + "\nSPOT DONE", flush=True)


if __name__ == "__main__":
    {"adni": adni, "sim": sim, "spot": spot}[sys.argv[1]](*sys.argv[2:])

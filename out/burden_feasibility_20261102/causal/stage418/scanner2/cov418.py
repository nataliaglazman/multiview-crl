"""Stage 418 (rules: RULES_C.md, described only): the scanner question read with stage 384's repaired reader. Saved products between people only; processor only.
  python cov418.py reads|bias|result O --side FOLDER_OF_RULES_S --fine FOLDER_OF_RULES_1MM --adni A [--jobs J]"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

import aside418 as S
import detail192 as F1
import levels_real418 as J
import look418 as K
import read384 as Q
import read406 as V
import recount384 as C
import repair384 as P

HOWS, LIGHT = J.HOWS, .1
SETS = {"side": {"+".join(b): b for runs in S.OUT.values() for b in runs}, "fine": {n: n.split("+") for n in F1.COV}}
PAIRS = [("local 512", "contrastive"), ("local 512", "small matches"), ("contrastive + local 512", "contrastive"), ("small matches + local 512", "small matches"), ("contrastive + local 128", "contrastive"), ("contrastive + local 128", "contrastive + plain 128"), ("small matches + local 128", "small matches + plain 128"), ("small matches", "contrastive"), ("contrastive", "autoencoder")]
FINE = [("x42+h128N", "x42+p128N"), ("x42+h128N", "x42"), ("h512N", "x42"), ("Rc0+gN", "Rc0+gpN"), ("Rc0+gN", "Rc0+Rc1"), ("gN", "gpN")]


class Reader:
    """repair384.read, with what does not depend on the targets worked out once: the covariates are part of the model, without a penalty, and count in the leave-one-out errors."""

    def __init__(self, k, wide, fit, new, c):
        g, size, (a, b) = k, np.diag(k), (c[fit], c[new])
        gram, cross, s, t, self.used = P.cleared(g[np.ix_(fit, fit)], g[np.ix_(new, fit)], size[fit], size[new], a, b)
        eig, self.basis = np.linalg.eigh(gram)
        self.gram, self.cross, self.eig, self.kernels = gram, cross, np.clip(eig, 0, None), []
        near, away = np.maximum(s[:, None] + s[None] - 2 * gram, 0), np.maximum(t[:, None] + s[None] - 2 * cross, 0)
        for w in C.WIDTHS:
            kk, ko = np.exp(-w / wide * near), np.exp(-w / wide * away)
            kk, ko, _, _, _ = P.cleared(kk, ko, np.ones(len(kk)), np.ones(len(ko)), a, b)
            lam, vec = np.linalg.eigh(kk)
            self.kernels.append((np.clip(lam, 0, None), vec, ko))

    def ridge(self, y, ridge):
        dual = self.basis @ ((self.basis.T @ y) / (self.eig[:, None] + ridge))
        return self.cross @ dual, y - self.gram @ dual

    def choose(self, y):
        """The ridge penalty and the kernel's width and penalty of each target."""
        ridge = C.RIDGES[C.errors(y, self.basis, self.eig, C.RIDGES, self.used).argmin(0)]
        rest = self.ridge(y, ridge)[1]
        e = np.concatenate([C.errors(rest, vec, lam, C.ALPHAS, self.used) for lam, vec, _ in self.kernels])
        return ridge, e.argmin(0)

    def guess(self, y, ridge, best, light=1.0):
        out, rest = self.ridge(y, ridge * light)
        for b in np.unique(best):
            at, (lam, vec, ko) = best == b, self.kernels[b // len(C.ALPHAS)]
            out[:, at] += ko @ (vec @ ((vec.T @ rest[:, at]) / (lam + C.ALPHAS[b % len(C.ALPHAS)] * light)[:, None]))
        return out


def keep(path, save, value):
    new = path.with_name(f".{path.name}")
    save(new, value) if save is np.save else save(new, **value)
    os.replace(new, path)


def read_one(O, src, tag, name, how):
    import bias304 as F

    path = O / f"reads/{tag}_{name}_{how}.npy"
    if path.exists():
        return
    os.sched_setaffinity(0, range(os.cpu_count()))
    p = Q.people_of(src, "cov")
    with np.load(src / "local/own.npz") as d, np.load(src / "local/people.npz") as e:
        y = np.hstack([p.y, d["own"][e["at"]], d["size"][e["at"]]])
    m, (k, wide) = (y - y.mean(0)) / y.std(0), Q.joined(src, SETS[tag][name], how, "cov")
    pred, seen = np.zeros(m.shape), np.zeros(m.shape)
    for f, (fit, new) in enumerate(p.folds):
        left, r = Q.without(p.cov, m, fit), Reader(k[f], wide[f], fit, new, p.cov)
        pred[new], seen[new] = r.guess(left[fit], *r.choose(left[fit])), left[new]
    keep(path, np.save, F.unread(F.weights(int(p.held.sum()), p.seed), seen[p.held], pred[p.held]))
    print(f"READ {tag} {name} {how}", flush=True)


def bias_one(O, src, name):
    """aside418.bias_out with the repaired reader: each drawn treatment and outcome read from the code, the covariates in the model. "usual": own settings; "bias": the outcome's settings for both, penalties a tenth."""
    import all371 as X
    import bias304 as F

    path = O / f"bias/{name}.npz"
    if path.exists():
        return
    os.sched_setaffinity(0, range(os.cpu_count()))
    t0, p = time.time(), Q.people_of(src, "cov")
    m = Q.without(p.cov, (p.y - p.y.mean(0)) / p.y.std(0), np.arange(len(p.y)))
    m = (m - m.mean(0)) / m.std(0)
    w, (ks, wide), n, held = F.weights(int(p.held.sum()), p.seed), Q.joined(src, SETS["side"][name], "side", "cov"), len(X.NAMES), p.held
    drawn, got = [F.studies(m[:, j], X.NAMES[j], F.K) for j in range(n)], {k: np.zeros((len(w), n)) for k in ("price", "bias", "usual")}
    left = {(way, i): np.zeros((int(held.sum()), n * F.K), np.float32) for way in ("usual", "bias") for i in (0, 1)}
    spot = np.cumsum(held) - 1
    for f, (fit, new) in enumerate(p.folds):
        r, on = Reader(ks[f], wide[f], fit, new, p.cov), held[new]
        for c in np.array_split(np.arange(n), 18):
            cols = slice(c[0] * F.K, (c[-1] + 1) * F.K)
            t, y = (Q.without(p.cov, np.hstack([drawn[j][i] for j in c]), fit) for i in (0, 1))
            own, his = r.choose(t[fit]), r.choose(y[fit])
            for i, (x, a) in enumerate(((t, own), (y, his))):
                left["usual", i][spot[new[on]], cols] = (x[new] - r.guess(x[fit], *a))[on]
                left["bias", i][spot[new[on]], cols] = (x[new] - r.guess(x[fit], *his, LIGHT))[on]
    for j in range(n):
        cols = slice(j * F.K, (j + 1) * F.K)
        got["price"][:, j] = F.price(w, *(drawn[j][i][held] for i in (0, 1))).mean(1)
        for way in ("usual", "bias"):
            got[way][:, j] = F.left(w, *(left[way, i][:, cols].astype(np.float64) for i in (0, 1))).mean(1)
    keep(path, np.savez, got)
    print(f"BIAS {name}: {time.time() - t0:.0f} s", flush=True)


def reads(a):
    from joblib import Parallel, delayed

    (a.o / "reads").mkdir(parents=True, exist_ok=True)
    todo = [(src, tag, n, h) for tag, src in (("side", a.side), ("fine", a.fine)) for n in SETS[tag] for h in HOWS]
    Parallel(n_jobs=a.jobs)(delayed(read_one)(a.o, *t) for t in todo)
    print("READS", len(todo), flush=True)


def bias(a):
    from joblib import Parallel, delayed

    (a.o / "bias").mkdir(parents=True, exist_ok=True)
    Parallel(n_jobs=a.jobs)(delayed(bias_one)(a.o, a.side, n) for n in SETS["side"])
    print("BIAS", len(SETS["side"]), flush=True)


def programs(A):
    """RULES_C2.md: stage 384's repaired program and this one on the same products of the 16 regions, both now."""
    import repair384 as P384

    O = A / "stage384"
    p = Q.people_of(O, "cov")
    m, far = (p.y - p.y.mean(0)) / p.y.std(0), 0.0
    k, wide = Q.joined(O, ["Rc0"], "side", "cov")
    for f, (fit, out) in enumerate(p.folds):
        y, g, size = Q.without(p.cov, m, fit), k[f], np.diag(k[f])
        r = Reader(g, wide[f], fit, out, p.cov)
        far = max(far, float(np.abs(P384.read(g[np.ix_(fit, fit)], g[np.ix_(out, fit)], size[fit], size[out], wide[f], y[fit], p.cov[fit], p.cov[out]) - r.guess(y[fit], *r.choose(y[fit]))).max()))
    return far


def result(a):
    import all371 as X

    O, groups, main = a.o, json.loads((S.H / "groups419.json").read_text())["groups"], X.weights(X.COUNTS)
    zero, ten = np.zeros(253), np.zeros(10)
    columns = {"whole": np.r_[main, zero, ten], "own": np.r_[zero, main, ten], "own, faint third": np.r_[zero, np.isin(X.NAMES, groups["faint"]) / len(groups["faint"]), ten]}
    read = {(t, n, h): 1 - np.load(O / f"reads/{t}_{n}_{h}.npy") for t in SETS for n in SETS[t] for h in HOWS}
    raw = {n: dict(np.load(O / f"bias/{n}.npz")) for n in SETS["side"]}
    if not all(np.isfinite(x).all() for x in read.values()) or not all(np.isfinite(x[k]).all() for x in raw.values() for k in x):
        raise SystemExit("A CHECK FAILS: something is not finite")
    again = np.load(a.adni / "stage384/cov2/cov_Rc_0_side.npy")   # stage 384's own repaired reading of the same 16 regions, 253 measures
    far = float(np.abs(1 - again - read["fine", "Rc0", "side"][:, :253]).max()) if again.shape[1] == 253 else None
    gate = {"against stage 384's repaired reading": far, "worst whole reading": min(float(x[0] @ columns["whole"]) for x in read.values())}
    gate["first check, .001 for every measure and draw"] = "FAILED" if far is None or not far <= 1e-3 else "passed"
    gate["the two programs, largest difference of a prediction"] = programs(a.adni)
    gate["mean of the 253, saved and here"] = [float(1 - again[0].mean()), float(read["fine", "Rc0", "side"][0, :253].mean())]
    if not (gate["the two programs, largest difference of a prediction"] <= 1e-6 and abs(np.subtract(*gate["mean of the 253, saved and here"])) <= .005):
        raise SystemExit(f"THE NEW CHECK FAILS, no table: {gate}")
    f3 = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
    seen = {(arm, h, c): J.drawn(np.stack([read["side", "+".join(b), h] @ w for b in runs])) for arm, runs in S.OUT.items() for h in HOWS for c, w in columns.items()}
    left = {(arm, how): J.drawn(np.stack([raw["+".join(b)][how] @ main for b in runs])) for arm, runs in S.OUT.items() for how in ("usual", "bias", "price")}
    out = {"checks": gate, "sets": {}, "compared": {}}
    for arm in S.OUT:
        out["sets"][arm] = {f"{c}, {h}": V.ends(seen[arm, h, c]) for c in columns for h in HOWS} | {how: V.ends(left[arm, how]) for how in ("usual", "bias", "price")}
    for x, y in PAIRS:
        x_, y_ = f"{x}, scanner out", f"{y}, scanner out"
        out["compared"][f"{x} against {y}"] = {"less bias by": V.ends(left[y_, "usual"] - left[x_, "usual"]), "gentler": V.ends(left[y_, "bias"] - left[x_, "bias"]), **{c: V.ends(seen[x_, "side", c] - seen[y_, "side", c]) for c in columns}}
    out["1 mm, sets"] = {n: {f"{c}, {h}": V.ends(read["fine", n, h] @ w) for c, w in columns.items() for h in HOWS} for n in SETS["fine"]}
    out["1 mm, compared"] = {f"{x} against {y}": {c: V.ends((read["fine", x, "side"] - read["fine", y, "side"]) @ w) for c, w in columns.items()} for x, y in FINE}
    lines = [json.dumps(gate), "", "scanner, protocol, mask, age and sex in the model. set | bias usual | gentler | nothing adjusted | " + " | ".join(columns) + "   (R2 from T1, FLAIR, both)"]
    lines += [f"{arm} | {v['usual'][0]:.3f} | {v['bias'][0]:.3f} | {v['price'][0]:.3f} | " + " | ".join(", ".join(f"{v[f'{c}, {h}'][0]:.3f}" for h in HOWS) for c in columns) for arm, v in out["sets"].items()]
    lines += ["", "above 0: the first is better. less bias by; gentler; " + "; ".join(columns)] + [f"{k}: " + "; ".join(f3(x) for x in v.values()) for k, v in out["compared"].items()]
    lines += ["", "1 mm (RULES_1MM.md), readings only"] + [f"{n} | " + " | ".join(", ".join(f"{v[f'{c}, {h}'][0]:.3f}" for h in HOWS) for c in columns) for n, v in out["1 mm, sets"].items()] + [f"{k}: " + "; ".join(f3(x) for x in v.values()) for k, v in out["1 mm, compared"].items()]
    old = json.loads((a.side / "result.json").read_text())["compared"] if (a.side / "result.json").exists() else {}
    before = old.get("local 512 against contrastive")
    if before:
        now, word = out["compared"]["local 512 against contrastive"], {}
        for c in ("whole", "own", "less bias by", "gentler"):
            word[c] = "STANDS" if now[c][0] >= before[c][0] / 2 and now[c][1] > 0 else "MAY BE THE SCANNER"
        out["is it the scanner"] = {c: {"before": before[c], "scanner out": now[c], "word": w} for c, w in word.items()}
        lines += ["", "IS IT THE SCANNER (local 512 against contrastive): " + "; ".join(f"{c}: {w}, before {f3(before[c])}, after {f3(now[c])}" for c, w in word.items())]
    lines = ["The first check (RULES_C.md, .001 for every measure and draw) FAILED; this table rests on the new check of RULES_C2.md; described only, means over measures only", *lines]
    a.out.mkdir(exist_ok=True)
    (a.out / "result.json").write_text(json.dumps(out, indent=1))
    (a.out / "result.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nRESULT DONE", flush=True)


def main():
    q = argparse.ArgumentParser()
    q.add_argument("what", choices=("reads", "bias", "result"))
    q.add_argument("o", type=Path)
    for x in ("--side", "--fine", "--adni", "--out"):
        q.add_argument(x, type=Path, required=True)
    q.add_argument("--jobs", type=int, default=8)
    a = q.parse_args()
    K.free()
    a.o.mkdir(parents=True, exist_ok=True)
    globals()[a.what](a)


if __name__ == "__main__":
    import cov418  # so that workers load these functions by name

    cov418.main()

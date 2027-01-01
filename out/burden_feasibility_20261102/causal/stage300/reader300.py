"""Stage 300, a check of the reader (plan: NOTES.md, 22 Dec 07:40, before running; described, no rule, no training).
Is the regional code's shortfall on ventricle and sulcal the code's, or the reader's? Two readers, each with its own
setting per part, on stage 286's targets and folds:
  wide:   one RBF kernel on the whole code, the grid scaled to its width;
  blocks: the same choices, plus one RBF kernel per block of units averaged over blocks, alone or mixed half and half.
Run from the repo root with PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
    python out/burden_feasibility_20261102/causal/stage300/reader300.py OUT.json [--jobs 9] [--test]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.model_selection import KFold

HERE = Path(__file__).resolve().parent
CAUSAL = HERE.parent
sys.path.insert(0, str(CAUSAL / "stage286"))
sys.path.insert(0, str(CAUSAL / "stage286" / "posthoc"))
import g09_swap as SW  # noqa: E402  (stage 286's post hoc: the g09 swaps; puts core271 and read286 on the path)
import rules286 as R86  # noqa: E402

K, R6 = SW.K, SW.R6
NAMES, VIEWS, SEEDS = R6.NAMES, R6.NC.VIEWS, SW.SEEDS
P = "ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_codebatch_predict0"
C_ALL = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)  # gamma = c / units
C_BLOCK = (0.03, 0.1, 0.3, 1.0, 3.0)  # gamma = c / units in the block
ALPHAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)


def distances(x):
    return K._sqdist(x, x, same=True)


def kernels(x, width):
    """[(name, kernel)]: the whole-code ones first ('wide' chooses among these), then the block ones and the mixes."""
    n, d = x.shape
    whole = [(("all", c), np.exp(-c / d * distances(x))) for c in C_ALL]
    cuts = [slice(i, i + width) for i in range(0, d, width)]
    parts = [distances(x[:, cut]) for cut in cuts]
    block = [(("blocks", c), sum(np.exp(-c / width * p) for p in parts) / len(parts)) for c in C_BLOCK]
    mixed = [(("mixed", a[1], b[1]), (ka + kb) / 2) for a, ka in whole for b, kb in block]
    return whole + block + mixed


def fit_predict(k_in, k_out, y, alphas):
    """Kernel ridge at every alpha: (alphas, rows, targets)."""
    values, vectors = np.linalg.eigh(k_in)
    turned, out = vectors.T @ y, k_out @ vectors
    return np.stack([out @ (turned / (np.maximum(values, 0) + a)[:, None]) for a in alphas])


def read(code, own, width, whole_only=len(C_ALL), alphas=ALPHAS, kernel_list=None):
    """Own-part R2 and predictions per reader. Same folds as stage 286's reader; standardized the same way."""
    x, y = R6.O.standardized(code), R6.O.standardized(own)
    ks = kernels(x, width) if kernel_list is None else kernel_list(x)
    pred = {"wide": np.empty_like(y), "blocks": np.empty_like(y)}
    picks = {"wide": [], "blocks": []}
    for tr, te in R6.O.FOLDS.split(x):
        scores = np.zeros((len(ks), len(alphas), y.shape[1]))
        inner = list(KFold(3).split(tr))
        for i, (_, k) in enumerate(ks):
            for a, b in inner:
                itr, ite = tr[a], tr[b]
                p = fit_predict(k[np.ix_(itr, itr)], k[np.ix_(ite, itr)], y[itr], alphas)
                scores[i] += K._r2_cols(y[ite], p) / len(inner)
        for reader, top in (("wide", whole_only), ("blocks", len(ks))):
            best = scores[:top].reshape(top * len(alphas), -1).argmax(0)
            for j, b in enumerate(best):
                k, a = ks[b // len(alphas)][1], alphas[b % len(alphas)]
                pred[reader][te, j] = k[np.ix_(te, tr)] @ K._solve(k[np.ix_(tr, tr)], y[tr][:, [j]], a)[:, 0]
            picks[reader].append([[*map(str, ks[b // len(alphas)][0]), alphas[b % len(alphas)]] for b in best])
    out = {}
    for reader, p in pred.items():
        r2 = 1 - ((y - p) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)
        pair = R6.NC.PAIR
        out[reader] = {"own_r2": dict(zip(NAMES, map(float, r2))), "picks": picks[reader],
                       "kernel": [float(R6.NC.spectrum(y, p)[-1]), float(R6.NC.spectrum(y[:, pair], p[:, pair])[-1])]}
    return out


def arms(ref):
    """{label: (code (2, 1000, units), block width)}; every arm's rows are checked against the reference bundle."""
    refs, out = [ref], {}

    def saved(path):
        t1, flair, own = R6.NC.load(path, refs)
        if not np.allclose(own, ref["z_own"]):
            raise SystemExit(f"{path}: other own parts")
        return np.stack([t1, flair]).astype(np.float64)

    for s in range(66, 76):
        out[f"g10_s{s}"] = (saved(CAUSAL / f"{P}_c10_20k_s{s}.npz"), 5)
    for s in SEEDS:
        out[f"g128_s{s}"] = (saved(CAUSAL / "stage286" / "bundles" / f"{P}_c128_20k_s{s}.npz"), 8)
        out[f"er_s{s}"] = (saved(HERE / "codes" / f"er_s{s}.npz"), 8)
        out[f"swap_s{s}"] = (saved(CAUSAL / "stage293" / "codes" / f"swap_s{s}.npz"), 8)
        c = SW.codes(s, ref["z_content"])
        for label, key in (("r", "R"), ("r285", "R285"), ("rrand", "R+g09 random"), ("re09", "R+g09 E")):
            out[f"{label}_s{s}"] = (c[key], 8)
    return out


def one(label, view, code, own, width):
    return label, view, read(code, own, width)


def test(ref):
    """With stage 145's grid, the 'wide' reader must equal the per-block reader (kernel_r2_multi)."""
    code, own = SW.codes(166, ref["z_content"])["R285"][0], ref["z_own"].astype(np.float64)
    old = lambda x: [(("all", g), np.exp(-g * distances(x))) for g in K.GAMMAS]
    got = read(code, own, 8, whole_only=len(K.GAMMAS), alphas=K.ALPHAS, kernel_list=old)["wide"]["own_r2"]
    want = K.kernel_r2_multi(code, own)
    gap = max(abs(got[f] - w) for f, w in zip(NAMES, want))
    print(f"test: stage 145's grid through this reader against kernel_r2_multi, largest difference {gap:.1e}")
    # a curved signal in one block of 16: the block kernels must read it, and nothing may read noise
    rng = np.random.default_rng(0)
    x = rng.normal(size=(1000, 128))
    y = np.column_stack([np.sin(2 * x[:, 72]) + x[:, 73] * x[:, 74], rng.normal(size=1000), x[:, :8].sum(1)] + [x[:, j] for j in (9, 20, 30, 40)])
    r = read(x, y, 8)
    print("test: curved signal in one block, noise, a straight line:",
          {k: [round(v, 2) for v in list(r[k]["own_r2"].values())[:3]] for k in r})
    if gap > 1e-6 or r["blocks"]["own_r2"]["brain"] < r["wide"]["own_r2"]["brain"] or r["blocks"]["own_r2"]["ventricle"] > 0.02:
        raise SystemExit("test failed")


def report(rows):
    groups = {}
    for label, views in rows.items():
        arm, s = label.rsplit("_s", 1)
        groups.setdefault(arm, {})[int(s)] = views
    names = {"g10": "E10", "g128": "G128", "er": "ER", "swap": "swapped", "r": "R", "rrand": "R+g09 random",
             "re09": "R+g09 E", "r285": "R285"}
    for reader in ("wide", "blocks"):
        view = {a: {s: {v: r[v][reader] for v in VIEWS} for s, r in g.items()} for a, g in groups.items()}
        print(f"\nreader {reader}: own parts, weaker view, medians (lowest-highest)")
        for a, name in names.items():
            cells = []
            for f in NAMES:
                x = np.sort([R86.weaker(r, f) for r in view[a].values()])
                cells.append(f"{f} {np.median(x):+.3f} ({x[0]:+.2f}-{x[-1]:+.2f})")
            held = sum(all(min(r[v]["kernel"]) >= R6.NC.HOLD for v in VIEWS) for r in view[a].values())
            print(f"  {name:13s} " + "  ".join(cells) + f" | complete {held} of {len(view[a])}")
        for a, b in (("er", "g10"), ("er", "g128"), ("er", "r"), ("er", "rrand"), ("er", "swap"), ("swap", "g10"),
                     ("swap", "g128"), ("r", "g10"), ("r", "g128"), ("r285", "g128"), ("re09", "rrand")):
            words = {"the regional code reads more": f"{names[a]} more", "the whole-brain code reads more": f"{names[b]} more"}
            print(f"  {names[a]} - {names[b]}: " + "; ".join(
                f"{f} {d:+.3f} {words.get(w, w)}" for f, (d, w) in R86.rule_f(view[a], view[b]).items()))
        ends, fits = {"smallest c": 0, "largest c": 0, "smallest penalty": 0, "largest penalty": 0}, 0
        for g in groups.values():
            for r in g.values():
                for v in VIEWS:
                    for fold in r[v][reader]["picks"]:
                        for f, pick in zip(NAMES, fold):
                            if r[v][reader]["own_r2"][f] < 0.10:
                                continue
                            fits += 1
                            low = {"all": [C_ALL[0]], "blocks": [C_BLOCK[0]], "mixed": [C_ALL[0], C_BLOCK[0]]}[pick[0]]
                            top = {"all": [C_ALL[-1]], "blocks": [C_BLOCK[-1]], "mixed": [C_ALL[-1], C_BLOCK[-1]]}[pick[0]]
                            cs = [float(c) for c in pick[1:-1]]
                            ends["smallest c"] += any(c == x for c, x in zip(cs, low))
                            ends["largest c"] += any(c == x for c, x in zip(cs, top))
                            ends["smallest penalty"] += pick[-1] == ALPHAS[0]
                            ends["largest penalty"] += pick[-1] == ALPHAS[-1]
        print(f"  fits at the grid's ends (parts reading at least .10, {fits} fits): "
              + ", ".join(f"{k} {n / fits:.0%}" for k, n in ends.items()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--jobs", type=int, default=9)
    p.add_argument("--test", action="store_true")
    a = p.parse_args()
    ref = np.load(SW.REF, allow_pickle=True)
    if a.test:
        return test(ref)
    own = np.asarray(ref["z_own"], np.float64)
    codes = arms(ref)
    tasks = [(label, v, code[i], own, width) for label, (code, width) in codes.items() for i, v in enumerate(VIEWS)]
    rows = {}
    for label, v, r in Parallel(n_jobs=a.jobs)(delayed(one)(*t) for t in tasks):
        rows.setdefault(label, {})[v] = r
    Path(a.out).write_text(json.dumps(rows, indent=1))
    report(rows)


if __name__ == "__main__":
    main()

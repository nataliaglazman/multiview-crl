"""Stage 418, the check without labels on the paper's simulated codes (rules: RULES_SB.md). Processor only.
  python simb418.py numbers BANK...   the scans' own numbers -> numbers_BANK.npz (main, faint, strong)
  python simb418.py test              made-up numbers with known answers
  python simb418.py read WORKERS      -> reads/NAME.json, never looks at an outcome
  python simb418.py answer            -> answer.txt, answer.json, scatter.png"""
import csv
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.model_selection import KFold

S = Path(__file__).resolve().parent
C, D = S.parents[1], S.parents[2]
sys.path[:0] = [str(S.parent), str(D), str(D.parents[1])]
sys.path += [str(C / f"stage{k}") for k in ("409", "355", "340", "343", "345", "330", "384", "406", "400", "326", "303", "96")]
SCANS, FILES, HALF, N, DRAWS = ("T1", "FLAIR"), ("t1_04", "flair"), 256, 2000, 1000
PENALTIES = 10.0 ** np.arange(0, 6.5, .5)
WAYS, LINE, SAFE = ("T1 to FLAIR", "FLAIR to T1"), .05, .0125


def roster():
    sys.path.insert(0, str(C / "stage378"))
    import inventory

    return inventory


def numbers(banks):
    import levels418 as T
    import local418 as L
    import look418 as K

    K.N_FIT, t0 = N, time.time()
    for b in banks:
        out = {}
        for scan, f in zip(SCANS, FILES):
            x = np.concatenate([np.asarray(np.load(roster().BANKS[b] / f"{s}_{f}.npy", mmap_mode="r"), np.float32) for s in ("train", "test")])
            shape = x.shape[1:]
            (at, x), = K.flat([x])
            both = L.numbers(L.seven(at, x, shape, own=False), HALF), L.numbers(np.concatenate(T.levels(at, x, shape), axis=1), HALF)
            n = np.hstack(both)
            n = (n - n[:N].mean(0)) / n[:N].std(0)
            if n.shape != (3000, 2 * HALF) or not np.isfinite(n).all():
                raise SystemExit("A CHECK FAILS: the numbers")
            out[scan] = n[N:]
            print(f"{time.time() - t0:.0f} s", b, scan, flush=True)
        np.savez(S / f"numbers_{b}.npz", **out)


def loo(x, y):
    """Ridge from centred x, one penalty for each column of y by leave-one-out, or none of it. Coefficients."""
    n, my = len(x), y.mean(0)
    lam, u = np.linalg.eigh(x @ x.T)
    on = lam > lam[-1] * 1e-10
    lam, u = lam[on], u[:, on]
    uy, best, pick = u.T @ (y - my), (((y - my) * n / (n - 1)) ** 2).sum(0), np.full(y.shape[1], -1)
    for i, p in enumerate(PENALTIES):
        h = (u**2) @ (lam / (lam + p)) + 1 / n
        e = (((y - my - u @ (uy * (lam / (lam + p))[:, None])) / (1 - h)[:, None]) ** 2).sum(0)
        pick, best = np.where(e < best, i, pick), np.minimum(e, best)
    shrink = np.where(pick >= 0, 1 / (lam[:, None] + PENALTIES[np.maximum(pick, 0)]), 0)
    return x.T @ (u @ (uy * shrink)), my


def two_steps(code, own, other):
    """Per person and number: what is left after (i), after (i)+(ii), after (i)+(ii) with another person's numbers; and what there was."""
    import nonlinear_complete as R
    from sklearn.kernel_ridge import KernelRidge

    x, n = R.O.standardized(code), len(code)
    strange = own[np.random.default_rng(4181).permutation(n)]
    left = np.empty((4, *other.shape))
    for tr, te in R.O.FOLDS.split(x):
        mean = other[tr].mean(0)
        y = other[tr] - mean
        g = R.GridSearchCV(KernelRidge(kernel="rbf"), R.GRID, cv=3).fit(x[tr], y)
        after = np.empty_like(y)
        for a, b in KFold(5, shuffle=True, random_state=1).split(tr):
            m = y[a].mean(0)
            after[b] = y[b] - m - KernelRidge(kernel="rbf", **g.best_params_).fit(x[tr][a], y[a] - m).predict(x[tr][b])
        first = other[te] - mean - g.predict(x[te])
        left[0, te], left[3, te] = first, other[te] - mean
        for k, z in ((1, own), (2, strange)):
            m = z[tr].mean(0)
            w, c = loo(z[tr] - m, after)
            left[k, te] = first - c - (z[te] - m) @ w
    return left


def shares(left):
    """Gain, share, R2 of (i), of (i)+(ii); each: all people, then the draws. Then the same gain and share with another person's numbers."""
    n = left.shape[1]
    w = np.vstack([np.ones(n), np.random.default_rng(418).multinomial(n, np.full(n, 1 / n), DRAWS)])
    sq = [w @ (e**2) for e in left]
    r = [1 - (e / sq[3]).mean(1) for e in sq[:3]]
    return {"gain": r[1] - r[0], "share": (r[1] - r[0]) / r[1], "code": r[0], "with": r[1], "another": (r[2] - r[0]) / r[2]}


def one(job):
    from threadpoolctl import threadpool_limits

    name, bank, file = job
    path = S / f"reads/{name}.json"
    if path.exists():
        return
    with np.load(file, allow_pickle=False) as d:   # the codes only
        code = d["code_test"].astype(float)
    with np.load(S / f"numbers_{bank}.npz") as d:
        x = [d[v] for v in SCANS]
    assert code.shape[:2] == (2, 1000)
    out = {}
    with threadpool_limits(limits=1):
        for v, way in enumerate(WAYS):
            got = shares(two_steps(code[v], x[v], x[1 - v]))
            out[way] = {k: [float(q[0]), *map(float, np.percentile(q[1:], [2.5, 97.5]))] for k, q in got.items()}
    path.with_suffix(".part").write_text(json.dumps(out))
    path.with_suffix(".part").rename(path)


def read(workers):
    (S / "reads").mkdir(exist_ok=True)
    jobs, t0 = [(n, b, f) for _, _, n, _, b, f in roster().roster()], time.time()
    assert len(jobs) == 130
    with mp.get_context("spawn").Pool(workers) as pool:
        for i, _ in enumerate(pool.imap(one, jobs), 1):
            if i % 10 == 0:
                print(f"{time.time() - t0:.0f} s", i, flush=True)
    print("READ DONE", flush=True)


def test():
    """Four curved shared causes in 512 numbers of each scan, style and noise; a code that holds all four, bent, and one that lacks the faint fourth."""
    rng = np.random.default_rng(5)
    z = rng.normal(size=(1000, 4))
    f = np.c_[z, np.tanh(z), z[:, :1] * z[:, 1:2]]
    f[:, 3] *= .5
    f[:, 7] *= .5
    x = []
    for _ in SCANS:
        y = f @ rng.normal(size=(9, 512)) * .5 + rng.normal(size=(1000, 6)) @ rng.normal(size=(6, 512)) * .5 + rng.normal(size=(1000, 512))
        x.append((y - y.mean(0)) / y.std(0))
    q = np.linalg.qr(rng.normal(size=(4, 4)))[0]
    for label, c in (("holds all", np.c_[z @ q + .3 * np.tanh(2 * z @ q), .05 * rng.normal(size=(1000, 1))]), ("lacks the fourth", z[:, :3]), ("holds nothing", rng.normal(size=(1000, 4)))):
        t = time.time()
        s = shares(two_steps(c, x[0], x[1]))
        print(label, {k: round(float(v[0]), 4) for k, v in s.items()}, "interval of the gain", np.percentile(s["gain"][1:], [2.5, 97.5]).round(4), f"{time.time() - t:.0f} s", flush=True)


def answer():
    got = {n: json.loads((S / f"reads/{n}.json").read_text()) for _, _, n, _, _, _ in roster().roster()}
    rows = {r["name"]: r for r in csv.DictReader(open(C / "stage378/by_model.csv"))}
    worst = {r["name"]: float(r["weakest"]) for f in ("by_model.csv", "extra_by_model.csv") for r in csv.DictReader(open(C / f"stage373/{f}"))}
    flag = {n: any(g[w]["share"][0] >= LINE and g[w]["gain"][1] > 0 for w in WAYS) for n, g in got.items()}
    size = {n: max(g[w]["share"][0] for w in WAYS) for n, g in got.items()}
    full = {n: rows[n]["complete"] == "1" for n in got}
    group = {n: rows[n]["group"] for n in got}
    spot = {n for n in got if group[n] in ("w", "wr", "h11")}
    main = [n for n in got if n not in spot]
    low = {n: worst[n] if n not in spot else min(float(rows[n]["spot_t1"]), float(rows[n]["spot_flair"])) for n in got}
    miss, hold = [n for n in main if not full[n]], [n for n in main if full[n]]
    assert (len(miss), len(hold)) == (67, 33)
    caught, cleared = sum(flag[n] for n in miss), sum(not flag[n] for n in hold)
    strange = {n: max(g[w]["another"][0] for w in WAYS) for n, g in got.items()}
    safe = max(strange.values()) < SAFE
    right = lambda a, b: sum((size[p] > size[q]) + .5 * (size[p] == size[q]) for p, q in zip(a, b))
    pairs = [(p, q) for p in miss for q in hold]
    near = [(p, q) for p, q in pairs if group[p] == group[q]]
    far = [(p, q) for p in spot for q in spot if not full[p] and full[q]]
    assert (len(near), len(far)) == (120, 200)
    word = "CAN'T TELL (safety)" if not safe else "THE CHECK WORKS ON THE 100 CODES" if caught >= .8 * 67 and cleared >= .8 * 33 else "THE CHECK FAILS ITS BAR"
    lines = [word, f"incomplete codes flagged {caught} of 67 (54 needed); complete codes cleared {cleared} of 33 (27 needed)", f"safety, largest share with another person's numbers {max(strange.values()):+.4f} (line {SAFE}): {'passes' if safe else 'FAILS'}",
             f"pairs ranked right: same training {right(*zip(*near))} of 120 (stage 378: 114); all {right(*zip(*pairs))} of 2211", f"faint spot: flagged {sum(flag[n] for n in spot if not full[n])} of 20; codes that hold everything cleared {sum(not flag[n] for n in spot if full[n])} of 10; pairs ranked right {right(*zip(*far))} of 200", "",
             "group | codes | complete | flagged incomplete | flagged complete | share T1 to FLAIR, FLAIR to T1 (mean), incomplete / complete | R2 of (i), of both"]
    for g in dict.fromkeys(group.values()):
        k = [n for n in got if group[n] == g]
        m = lambda on, what, w: f"{np.mean([got[n][w][what][0] for n in on]):.3f}" if on else "-"
        a, b = [n for n in k if not full[n]], [n for n in k if full[n]]
        lines.append(f"{g} | {len(k)} | {len(b)} | {sum(flag[n] for n in a)} | {sum(flag[n] for n in b)} | " + ", ".join(f"{m(a, 'share', w)} / {m(b, 'share', w)}" for w in WAYS) + " | " + ", ".join(f"{m(k, 'code', w)}, {m(k, 'with', w)}" for w in WAYS))
    x = lambda on: np.percentile([size[n] for n in on], [0, 25, 50, 75, 100]).round(3).tolist()
    lines += ["", f"larger share, lowest, quarter, middle, three quarters, highest: incomplete {x(miss)}; complete {x(hold)}; faint spot {x([n for n in spot if not full[n]])}; holds everything {x([n for n in spot if full[n]])}"]
    (S / "answer.txt").write_text("\n".join(lines) + "\n")
    (S / "answer.json").write_text(json.dumps({"word": word, "codes": {n: {"group": group[n], "complete": full[n], "flagged": bool(flag[n]), "share": size[n], "worst own part": low[n]} for n in got}}, indent=1))
    print("\n".join(lines))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for on, c, mark, label in ((miss, "#c0504d", "o", "misses something (67)"), (hold, "#2f6fab", "o", "complete (33)"), ([n for n in spot if not full[n]], "#c0504d", "^", "misses the faint spot (20)"), ([n for n in spot if full[n]], "#2f6fab", "^", "holds everything, stronger spot (10)")):
        ax.scatter([low[n] for n in on], [size[n] for n in on], c=c, marker=mark, s=26, alpha=.75, label=label, linewidths=0)
    ax.axhline(LINE, color="0.4", lw=1, ls="--")
    ax.set(xlabel="Worst own part read from the code (R²)", ylabel="Missing share (no labels used)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(S / "scatter.png", dpi=200)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    what, *rest = sys.argv[1:]
    {"numbers": lambda: numbers(rest), "test": test, "read": lambda: read(int(rest[0])), "answer": answer}[what]()

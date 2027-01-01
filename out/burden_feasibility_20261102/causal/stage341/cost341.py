"""Stage 341, rule 4: what does a missed factor cost a treatment-effect estimate? Stage 303's studies, estimator and reader, on stage 332's eight factors.

    python cost341.py run N     N workers -> out/cost.txt, out/cost.json     (for every factor that rule 2 calls missed)
    python cost341.py try N     the same on made-up codes, 20 studies: one kind lacks the disc (a check of this file)
"""
import json
import multiprocessing as mp
import sys
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "stage303"), str(HERE.parent / "stage332")]
import cost303 as C  # noqa: E402  (sets one thread a process before numpy loads)
import numpy as np  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402

import run341 as R  # noqa: E402
import scenes332 as S  # noqa: E402

STEPS, LOOKS, MARGIN = (10000, 20000, 30000, 40000, 50000), S.LOOKS, .02


def begin():
    warnings.simplefilter("ignore")
    warnings.simplefilter("error", ConvergenceWarning)
    global Z, FOLDS
    Z = S.held_out_parts()["z"].astype(float)
    FOLDS = C.folds_for(len(Z))


def control(what):
    return C.control_rows(Z, FOLDS, *what)


def off_only(what):   # the holding codes, the factor drives nothing, not given
    codes, task, j = what
    s = C.studies(Z, task, j)["off"]
    return [(label, task, C.fit(s, np.c_[s["w"], code], FOLDS, s["w"].shape[1])[0]) for label, code in codes.items()]


def full(what):
    codes, task, j = what
    return C.code_rows(Z, codes, FOLDS, task, j)


def unread(what):
    label, code, j = what
    return label, float(1 - C.reader(code, Z)[j])


def one(p, holding, missing, j, tasks, steps):
    """holding, missing: step -> (seed, look) -> code. Everything rule 4 reads for one factor and one loss."""
    n = len(tasks)
    seeds = sorted({s for s, _ in next(iter(holding.values()))})
    worst = {}
    jobs = [({(step, *k): c for step in steps for k, c in holding[step].items()}, t, j) for t in tasks]
    rows = [r for part in p.imap(off_only, jobs) for r in part]
    for step in steps:
        worst[step] = float(np.mean([abs(np.mean([e for (st, s, l), _, e in rows if (st, s, l) == (step, s0, l0)])) for s0 in seeds for l0 in LOOKS]))
    step = min(steps, key=lambda s: worst[s])
    codes = {(kind, *k): c for kind, which in (("hold", holding), ("miss", missing)) for k, c in which[step].items()}
    e = {}
    for part in p.imap(full, [(codes, t, j) for t in tasks]):
        for cond, given, kind, s, look, task, error, _ in part:
            e.setdefault((cond, given, kind, look), {})[s, task] = error
    e = {k: np.array([[v[s, t] for t in tasks] for s in seeds]) for k, v in e.items()}
    ctl = {}
    for part in p.imap(control, [(t, j) for t in tasks]):
        for cond, arm, task, error, _ in part:
            ctl.setdefault((cond, arm), {})[task] = error
    ctl = {k: np.array([v[t] for t in tasks]) for k, v in ctl.items()}
    u = dict(p.imap(unread, [(k, c, j) for k, c in codes.items()]))
    share = float(1 - C.reader(np.delete(Z, j, axis=1), Z[:, [j]])[0])

    rng = np.random.default_rng(341)
    a = np.array([np.bincount(rng.integers(len(seeds), size=len(seeds)), minlength=len(seeds)) for _ in range(10000)]) / len(seeds)
    b = np.array([np.bincount(rng.integers(n, size=n), minlength=n) for _ in range(10000)]) / n
    crossed = lambda x: ((a @ x) * b).sum(1)
    left = {c: ctl[c, "six"] - ctl[c, "seven"] for c in ("on", "off")}   # stage 303's names: every factor but this one, every factor
    leave = {c: C.ci(x.mean(), b @ x) for c, x in left.items()}
    price = (left["on"] - left["off"]).mean() / share
    price_drawn = b @ (left["on"] - left["off"]) / share
    gate = all(abs(ctl[c, "seven"].mean()) <= .03 for c in ("on", "off")) and leave["on"][0] >= MARGIN and leave["on"][1] > 0 and C.inside(leave["off"])
    out = dict(step=step, off_bias_of_holding_codes=worst, gate=bool(gate), all_true={c: float(ctl[c, "seven"].mean()) for c in ("on", "off")}, leaving_out=leave,
               no_code={c: float(ctl[c, "tabular"].mean()) for c in ("on", "off")}, share_not_predicted_by_the_others=share, price=C.ci(price, price_drawn), looks={})
    for look in LOOKS:
        gap = {(c, g): e[c, g, "miss", look] - e[c, g, "hold", look] for c in ("on", "off") for g in (0, 1)}
        gone = e["on", 0, "miss", look] - e["on", 1, "miss", look] - e["off", 0, "miss", look] + e["off", 1, "miss", look]
        share_unread = np.array([u["miss", s, look] for s in seeds])
        ci = lambda x: C.ci(x.mean(), crossed(x))
        r = dict(bias={f"{kind} {c}{' given' if g else ''}": float(e[c, g, kind, look].mean()) for kind in ("hold", "miss") for c in ("on", "off") for g in (0, 1)},
                 G_on=ci(gap["on", 0]), D=ci(gap["on", 0] - gap["off", 0]), D_given=ci(gap["on", 1] - gap["off", 1]), gone=ci(gone),
                 unread=dict(miss=float(share_unread.mean()), hold=float(np.mean([u["hold", s, look] for s in seeds]))),
                 gone_minus_rule=C.ci(gone.mean() - price * share_unread.mean(), crossed(gone) - price_drawn * (a @ share_unread)))
        r["costs"] = bool(r["D"][0] >= MARGIN and r["D"][1] > 0 and r["G_on"][1] > 0)
        r["by the rule"] = bool(C.inside(r["gone_minus_rule"]))
        r["explained"] = bool(C.inside(r["D_given"]))
        out["looks"][look] = r
    parts = {k: all(r[k] for r in out["looks"].values()) for k in ("costs", "by the rule", "explained")}
    out["parts"], out["word"] = parts, "not read: the gate fails" if not gate else "the cost rule holds here too" if all(parts.values()) else "; ".join(f"{k}: {'yes' if v else 'no'}" for k, v in parts.items())
    return out


def lines(title, x):
    show = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
    L = [f"{title}: {x['word']}", f"  codes of step {x['step']}; price {show(x['price'])}; leaving the factor out adds {show(x['leaving_out']['on'])} (on), {show(x['leaving_out']['off'])} (off); all true factors {x['all_true']['on']:+.3f}; gate {'passes' if x['gate'] else 'FAILS'}"]
    for look, r in x["looks"].items():
        b = r["bias"]
        L.append(f"  {look:8s} bias, on: missing {b['miss on']:.3f}, holding {b['hold on']:.3f}; off: {b['miss off']:.3f}, {b['hold off']:.3f}; D {show(r['D'])}; true value given, D {show(r['D_given'])}; gone minus rule {show(r['gone_minus_rule'])}; unread {r['unread']['miss']:.2f} / {r['unread']['hold']:.2f}")
    return L


def codes_of(name):
    d = np.load(R.RUNS / name / "run.npz")
    at = d["steps"].tolist()
    return {s: {(seed, look): d["codes"][at.index(s), i, l].astype(float) for i, seed in enumerate(range(1, 11)) for l, look in enumerate(LOOKS)} for s in STEPS}


if __name__ == "__main__":
    what, workers = sys.argv[1], int(sys.argv[2])
    with mp.get_context("spawn").Pool(workers, initializer=begin) as p:
        begin()
        if what == "try":
            j, rng, mix = S.FACTORS.index("disc"), np.random.default_rng(0), {}
            make = lambda keep: {(s, look): (Z[:, keep] + .3 * rng.standard_normal((1000, len(keep)))) @ np.linalg.qr(rng.standard_normal((len(keep), len(keep))))[0] for s in range(1, 4) for look in LOOKS}
            every, lacks = list(range(8)), [k for k in range(8) if k != j]
            x = one(p, {1: make(every)}, {1: make(lacks)}, j, range(20), (1,))
            print("\n".join(lines("made-up codes that lack the disc", x)))
            y = one(p, {1: make(every)}, {1: make(every)}, j, range(20), (1,))
            print("\n".join(lines("made-up codes that hold it", y)))
            sys.exit()
        rules, L, out = json.loads((HERE / "out/rules.json").read_text()), [], {}
        for f, r in rules["factors"].items():
            if not r["at"]:
                L.append(f"{f}: not missed, so no cost is read")
                continue
            for goal, label in (("match", "RULE 4, contrastive"), ("rebuild", "described only, autoencoder")):
                x = out[f"{goal} {f}"] = one(p, codes_of(f"{goal}_full"), codes_of(f"{goal}_{f}{r['at']}"), S.FACTORS.index(f), range(100), STEPS)
                L += lines(f"{label}, {f} at {r['at']}", x)
                print("\n".join(L[-4:]), flush=True)
    (HERE / "out/cost.txt").write_text("\n".join(L) + "\n")
    (HERE / "out/cost.json").write_text(json.dumps(out, indent=1))
    print("COST DONE")

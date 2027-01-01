"""Stage 323 (rules in causal/stage323/NOTES.md, written before any real result): two ways, without labels, to turn what the regional code holds
into less bias in stage 304's test. (1) Fewer numbers: the code's strongest components, fitted on the training people. (2) A gentler
adjustment: the treatment is read with the settings the reader chose for the outcome, and every penalty is made lighter. Same people,
measures, drawn studies, folds and resamples as stages 304 and 318. Nothing is trained. Group results only: no subject ID, no per-person value.

  python ways323.py part OUT.npz --set best|two --how both|T1|FLAIR --code E|R --numbers 0|32|64|128 --chunk I/N --measures F <input flags>  # cluster
  python ways323.py join OUT.json --parts DIR --parts318 DIR --parts304 DIR                                                              # cluster
  python ways323.py rule OUT.json [--out TXT]
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.linalg import hadamard

import bias304 as F
import both304 as B
import core281 as C
import why318 as W
from check318 import ends, middle, read

LIGHT = (1.0, 0.1, 0.01)  # what every penalty is multiplied by
WAYS = ("as now", "same settings", "a tenth", "a hundredth")
NUMBERS = (0, 32, 64, 128)  # components kept; 0 = the code as it is


def fewer(x, n_train, k):
    """The code's k strongest components in their natural proportions. The scaling and the components come from the training people alone; no
    label is used. The reader scales every column to the same size, which would blow up the weak components, so the components are turned by a
    fixed rotation after which every column has the same size already."""
    if not k:
        return x
    mean, sd = x[:n_train].mean(0), x[:n_train].std(0) + 1e-12
    z = (x - mean) / sd
    return z @ np.linalg.svd(z[:n_train], full_matrices=False)[2][:k].T @ hadamard(k) / np.sqrt(k)


def fold_fits(x_fit, x_held, m, a, y):
    """One fold of the reader (F.reader). Returns the measure's prediction and, per way, those of the treatments and the outcomes. "as now":
    each target with its own settings. The others: both with the settings chosen for that study's outcome, every penalty times LIGHT."""
    import panel_check
    import score260

    g, q, k = score260.GRIDS["wide"], m.shape[1], a.shape[1]
    kern = panel_check.LooKernel(x_fit, x_held, gammas=g["gammas"], alphas=g["alphas"])
    own, best, first = score260.kprime_columns(kern, np.hstack([m, a, y]), g["ridge"])
    out = {"as now": (own[:, q : q + k], own[:, q + k :])}
    settings = np.array([(width, penalty) for width in kern.kernels for penalty in kern.alphas])[best[q + k :]]
    x_fit, x_held = kern.design_train[:, 1:], kern.design_test[:, 1:]
    s, u = np.linalg.eigh(x_fit @ x_fit.T)
    s, across = np.maximum(s, 0.0)[:, None], (x_held @ x_fit.T) @ u
    parts = []
    for t in (a, y):
        mean = t.mean(0)
        parts.append((t - mean, mean, u.T @ (t - mean)))
    for way, light in zip(WAYS[1:], LIGHT):
        out[way] = []
        for t, mean, proj in parts:
            coef = proj / (s + first[q + k :] * light)
            p, resid = mean + across @ coef, t - u @ (s * coef)
            for width, (lam, vec, k_held) in kern.kernels.items():
                j = np.where(settings[:, 0] == width)[0]
                p[:, j] += k_held @ (vec @ ((vec.T @ resid[:, j]) / (lam[:, None] + settings[j, 1] * light)))
            out[way].append(p)
    return own[:, :q], out


def estimate(x, m, names, held, seed, k=None):
    """bias304.estimate for one code, under every way. Returns the bias with nothing adjusted (1 + resamples, measures), the unread share, the
    bias (ways, 1 + resamples, measures) and how much one study's estimate varies (ways, measures)."""
    import code_to_code as T

    k = k or F.K
    m = (m - m.mean(0)) / m.std(0)
    n, q = m.shape
    drawn = [F.studies(m[:, j], names[j], k) for j in range(q)]
    a, y = (np.hstack([d[i] for d in drawn]) for i in (0, 1))
    w = F.weights(int(held.sum()), seed)
    left, pm = {way: (a.copy(), y.copy()) for way in WAYS}, np.zeros(m.shape)
    for h in T.fold_list(n):
        fit = np.setdiff1d(np.arange(n), h)
        pm[h], got = fold_fits(*T.standardize(x[fit], x[h]), m[fit], a[fit], y[fit])
        for way in WAYS:
            for i in (0, 1):
                left[way][i][h] -= got[way][i]
    mean = lambda v: v.reshape(len(w), q, k).mean(2)
    slopes = {way: F.left(w, ra[held], ry[held]) for way, (ra, ry) in left.items()}
    return (mean(F.price(w, a[held], y[held])), F.unread(w, m[held], pm[held]), np.array([mean(slopes[way]) for way in WAYS]),
            np.array([slopes[way][0].reshape(q, k).std(1, ddof=1) for way in WAYS]))


SHUFFLED = "X"  # the control: the regional code with its people shuffled
PARTS = ([("best", "both", c, n, f"{i}/6") for n in (0, 64) for c in "ER" for i in range(6)] + [("best", "both", SHUFFLED, 0, f"{i}/6") for i in range(6)]
         + [("two", h, c, n, "0/1") for h in C.VIEWS for c in "ER" for n in (0, 64)] + [("best", "both", c, n, f"{i}/6") for n in (32, 128) for c in "ER" for i in range(6)])
GENTLE, COMPACT = "a tenth", 64
SAME, NEAR, CONTROL, LEAST, MARGIN = 1e-9, 0.002, 0.02, 0.01, 0.06


def name_of(s, h, c, n, chunk):
    return f"{s}_{h}_{c}_{n}_{chunk.replace('/', 'of')}"


def part_cmd(a):
    t0 = time.time()
    a.code, shuffled = ("E", True) if a.code == SHUFFLED else (a.code, False)
    reps, ids, labels = W.load(a)
    names, rows, y, _, seed = B.table("whole", ids, a)
    held = rows >= len(ids[0])
    i, n = (int(x) for x in a.chunk.split("/"))
    want = [B.LESION, F.VENT] if a.set == "two" else F.measures_of(a.measures)[i::n]
    y = y[:, [names.index(x) for x in want]]
    order = np.random.default_rng(323).permutation(len(rows)) if shuffled else np.arange(len(rows))
    got = [estimate(fewer(B.block(reps[lab], a.how), len(ids[0]), a.numbers)[rows][order], y, want, held, seed) for lab in labels]
    np.savez(a.out, names=want, labels=labels, ways=WAYS, held=int(held.sum()), price=got[0][0], **{k: np.array([g[j] for g in got]) for j, k in ((1, "unread"), (2, "bias"), (3, "spread"))})
    print(f"PART {a.set} {a.how} {SHUFFLED if shuffled else a.code} {a.numbers} {a.chunk}: {len(want)} measures, {int(held.sum())} held out, {time.time() - t0:.0f} s", flush=True)


def gather(folder, folder318, folder304):
    """{(set, how, code, numbers): {measure: {price (1001,), unread (seeds, 1001), bias (seeds, ways, 1001), spread (seeds, ways)}}} and the
    largest distances of "as now" to the numbers stages 318 and 304 saved."""
    got, gap = {}, {"reads": 0.0, "bias as now": 0.0, "nothing adjusted": 0.0}
    for s, h, c, n, chunk in PARTS:
        with np.load(Path(folder) / f"{name_of(s, h, c, n, chunk)}.npz") as d:
            assert tuple(d["ways"]) == WAYS and d["bias"].shape[:3] == (3, len(WAYS), 1001)
            for j, x in enumerate(d["names"].astype(str)):
                got.setdefault((s, h, c, n), {})[x] = {"price": d["price"][:, j], "unread": d["unread"][:, :, j], "bias": d["bias"][..., j], "spread": d["spread"][..., j]}
    far = lambda p, q: float(np.abs(p - q).max())
    for (s, h, c, n), rows in got.items():
        old = read(folder304 if c == "R" else folder318, f"{s}_{h}_{'R' if c == 'R' else 'E'}")
        assert set(old) == set(rows)
        for x, v in rows.items():
            gap["nothing adjusted"] = max(gap["nothing adjusted"], far(v["price"], old[x][2]))
            if n == 0 and c != SHUFFLED:
                gap["reads"], gap["bias as now"] = max(gap["reads"], far(v["unread"], old[x][1])), max(gap["bias as now"], far(v["bias"][:, 0], old[x][0]))
    return got, gap


def average(rows, key):
    return np.mean([v[key] for v in rows.values()], axis=0)


def change(new, old):
    """(seeds, 1 + resamples) twice: [change, low, high] of the seeds' medians and each seed's own change."""
    return {"delta": ends(middle(new) - middle(old)), "seeds": (new[:, 0] - old[:, 0]).tolist()}


def versus(e, r):
    return {"E": ends(middle(e)), "R": ends(middle(r)), "delta": ends(middle(e) - middle(r)), "pairs": (e[:, None, 0] - r[None, :, 0]).ravel().tolist()}


def join(a):
    got, gap = gather(a.parts, a.parts318, a.parts304)
    out = {"gate": gap, "average": {}, "lead": {}, "one": {}}
    mean = {k: average(v, "bias") for k, v in got.items() if k[0] == "best"}
    for (_, _, c, n), b in mean.items():
        rows = got["best", "both", c, n]
        typical = np.mean([np.sqrt(v["bias"][:, :, 0] ** 2 + v["spread"] ** 2) for v in rows.values()], axis=0)
        for j, way in enumerate(WAYS):
            out["average"][f"{c} {n} {way}"] = {"bias": ends(middle(b[:, j])), **change(b[:, j], mean["best", "both", "E" if c == SHUFFLED else c, 0][:, 0]),
                                                "read": float(np.median(1 - average(rows, "unread")[:, 0])), "rule": float(np.median(np.mean([v["price"][0] * v["unread"][:, 0] for v in rows.values()], axis=0))),
                                                "spread": float(np.median(average(rows, "spread")[:, j])), "typical": float(np.median(typical[:, j]))}
    price = float(np.mean([v["price"][0] for v in got["best", "both", "E", 0].values()]))
    out["control"] = {"nothing adjusted": price, **{way: out["average"][f"{SHUFFLED} 0 {way}"]["bias"][0] for way in WAYS}}
    e, r = mean["best", "both", "E", 0], mean["best", "both", "R", 0]
    for j, way in enumerate(WAYS):
        lead = middle(e[:, j]) - middle(r[:, j])
        rows = [got["best", "both", c, 0] for c in "ER"]
        out["lead"][way] = {**versus(e[:, j], r[:, j]), "grows": ends(lead - (middle(e[:, 0]) - middle(r[:, 0]))),
                            "lower in": int(sum(middle(rows[0][x]["bias"][:, j])[0] < middle(rows[1][x]["bias"][:, j])[0] for x in rows[0]))}
        for x, label in ((B.LESION, "lesion load"), (F.VENT, "right ventricle")):
            one = {c: sum(got["two", h, c, 0][x]["bias"][:, j] for h in C.VIEWS) / 2 for c in "ER"}
            out["one"][f"{label}, both scans, {way}"] = versus(*(got["best", "both", c, 0][x]["bias"][:, j] for c in "ER"))
            out["one"][f"{label}, one scan, {way}"] = versus(one["E"], one["R"])
    for x, label in ((B.LESION, "lesion load"), (F.VENT, "right ventricle")):
        out["one"][f"{label}, both scans, {COMPACT} numbers"] = versus(*(got["best", "both", c, COMPACT][x]["bias"][:, 0] for c in "ER"))
        out["one"][f"{label}, one scan, {COMPACT} numbers"] = versus(*(sum(got["two", h, c, COMPACT][x]["bias"][:, 0] for h in C.VIEWS) / 2 for c in "ER"))
    Path(a.out).write_text(json.dumps(out, default=float))
    print("JOINED", gap, flush=True)


def passed(g):
    return g["reads"] <= NEAR and g["bias as now"] <= NEAR and g["nothing adjusted"] <= SAME


def word_help(d):
    x, lo, hi = d["delta"]
    if x <= -LEAST and hi < 0 and max(d["seeds"]) < 0:
        return "it helps"
    return "it hurts" if x >= LEAST and lo > 0 and min(d["seeds"]) > 0 else "unclear"


def word_lesion(v):
    d, lo, hi = v["delta"]
    if d <= -MARGIN and hi < 0 and max(v["pairs"]) < 0:
        return "the regional code leaves less bias"
    return "the regional code leaves more bias" if d >= MARGIN and lo > 0 and min(v["pairs"]) > 0 else "no clear difference"


def rule(path, out=None):
    d = json.loads(Path(path).read_text())
    s, f = lambda x: f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]", lambda x: f"{x[0]:.3f} [{x[1]:.3f}, {x[2]:.3f}]"
    g, c, ok = d["gate"], d["control"], passed(d["gate"])
    fair = abs(c[GENTLE] - c["nothing adjusted"]) <= CONTROL
    lines = ["Gate, against the saved results: " + ", ".join(f"{k} within {v:.1e}" for k, v in g.items()) + (": PASSES" if ok else ": FAILS, nothing is read"),
             f"Control, a code that knows nothing: bias {c[GENTLE]:.3f} with a tenth of the penalties, {c['as now']:.3f} as now, {c['nothing adjusted']:.3f} with nothing adjusted: " + ("PASSES" if fair else "FAILS, the gentler adjustment is not read")]
    if ok:
        seeds = lambda v: ", ".join(f"{x:+.3f}" for x in v["seeds"])
        lines.append("\nRULE 1. The regional code's mean bias over the 84 measures, both scans, minus as now")
        for label, key, use in (("gentler adjustment (main)", f"E 0 {GENTLE}", fair), (f"{COMPACT} numbers", f"E {COMPACT} as now", True)):
            v = d["average"][key]
            lines.append(f"  {label:26s} {f(v['bias'])}, change {s(v['delta'])}, seeds {seeds(v)}: {word_help(v).upper() if use else 'NOT READ'}")
        lines.append("\nRULE 2. Lesion load, both codes with the gentler adjustment")
        for how in ("both scans", "one scan"):
            v = d["one"][f"lesion load, {how}, {GENTLE}"]
            lines.append(f"  {how:10s} regional {f(v['E'])}, whole-brain {f(v['R'])}, difference {s(v['delta'])}, seed pairs {min(v['pairs']):+.3f} to {max(v['pairs']):+.3f}: {word_lesion(v).upper() if fair else 'NOT READ'}")
        lines.append("\nShown beside it. Mean of the 84 measures, both scans: bias, change from as now with all numbers; R2; the cost rule; how much one study varies; its typical error")
        for code, label in (("E", "regional"), ("R", "whole-brain"), (SHUFFLED, "shuffled")):
            for n in NUMBERS if code != SHUFFLED else (0,):
                for way in WAYS:
                    v = d["average"][f"{code} {n} {way}"]
                    lines.append(f"  {label:11s} {n or 'all':>3} {way:13s} {v['bias'][0]:.3f}, {s(v['delta'])}; {v['read']:.3f}; {v['rule']:.3f}; {v['spread']:.3f}; {v['typical']:.3f}")
        lines.append("\nThe regional code's lead over the 84 measures (regional minus whole-brain); how it changes from as now; lower in")
        for way in WAYS:
            v = d["lead"][way]
            lines.append(f"  {way:13s} {s(v['delta'])}, seed pairs {min(v['pairs']):+.3f} to {max(v['pairs']):+.3f}; {s(v['grows'])}; {v['lower in']} of 84")
        lines.append("\nOne measure at a time (regional; whole-brain; difference)")
        lines += [f"  {k}: {f(v['E'])}; {f(v['R'])}; {s(v['delta'])}" for k, v in d["one"].items()]
    text = "\n".join(lines) + "\n"
    if out:
        Path(out).write_text(text)
    print(text, end="")
    return ok


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("part")
    r.add_argument("out")
    r.add_argument("--set", choices=("best", "two"), required=True)
    r.add_argument("--how", choices=B.HOW, required=True)
    r.add_argument("--code", choices=("E", "R", SHUFFLED), required=True)
    r.add_argument("--numbers", type=int, choices=NUMBERS, required=True)
    r.add_argument("--chunk", required=True)
    for flag in ("--measures", *B.FLAGS):
        r.add_argument(flag, required=True)
    j = sub.add_parser("join")
    j.add_argument("out")
    for flag in ("--parts", "--parts318", "--parts304"):
        j.add_argument(flag, required=True)
    u = sub.add_parser("rule")
    u.add_argument("result")
    u.add_argument("--out")
    sub.add_parser("list")
    a = p.parse_args()
    {"part": part_cmd, "join": join, "rule": lambda a: rule(a.result, a.out), "list": lambda a: print("\n".join(" ".join(map(str, x)) for x in PARTS))}[a.cmd](a)


if __name__ == "__main__":
    main()

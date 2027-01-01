"""Stage 406, the CPU jobs (rules in causal/stage406/rules_frozen.md): contrastive against autoencoder over six matched pairs of whole-brain networks. Nothing is trained.

  python read406.py arms O --adni A --jobs J        # gate R1 (people), gate arms first, gate R2 (stage 371's readings of nine of these codes again), then the rest
  python read406.py result O --adni A               # draws.npz, result.json, rule.txt
  python read406.py bias O --adni A --jobs J        # the second job: only if question 1 HOLDS
  python read406.py biasresult O --adni A           # bias_draws.npz, bias.json, bias.txt

Reader, folds, people, resamples, penalty grid and own parts are stage 400's (read400.py on read384.py, imported); the bias test is stage 384's bias_part. Files with one row a person stay in O on
the cluster; the draws files hold means over groups of measures per network and resample of the 272 people.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

import read384 as Q
import read400 as R

SEEDS = (42, 1, 2, 3, 4, 5)
KINDS = {"c": "contrastive", "a": "autoencoder", "ce": "contrastive, step 20,000", "ae": "autoencoder, step 20,000", "u": "untrained"}
FORMS = {"code": "codes", "last": "last layer", "p4": "4 mm", "p8": "8 mm"}
SETS = [f"{form}_{kind}{s}" for form in ("p8", "last", "p4", "code") for kind in KINDS for s in SEEDS]
GATE = {"c": "R1", "ce": "R1e", "ae": "P1e"}  # stage 371's names, seeds 42, 1, 2
MAIN, OWN, LINE, KEEP = R.MAIN, R.OWN, .02, 1e-4
WIDE = tuple(np.logspace(-7, 5, 25))
BIASED = [f"{form}_{kind}{s}" for form in ("p8", "code") for kind in ("c", "a") for s in SEEDS]


def people(O, A):
    """Stage 400's table (its 253 measures are stage 384's, and 12 own parts), gate R1."""
    who = np.load(A / "stage384/ids.npy").astype(str)
    with np.load(A / "stage384/local/people.npz") as d, np.load(A / "stage400/local/people.npz") as e:
        same = np.array_equal(d["rows"], e["rows"]) and np.array_equal(d["held"], e["held"]) and np.array_equal(d["y"], e["y"][:, :253]) and e["y"].shape[1] == 265
    if not (same and np.array_equal(np.load(O / "ids.npy").astype(str), who)):
        raise SystemExit("R1 FAILS: other people or measures than stage 384's, or another order")
    (O / "local").mkdir(exist_ok=True)
    for folder, table in ((O, "stage400"), (O / "bias_run", "stage384")):
        (folder / "local").mkdir(parents=True, exist_ok=True)
        link = folder / "local/people.npz"
        if not link.exists():
            link.symlink_to((A / table / "local/people.npz").resolve())


def products(O, block):
    """read400.gram for a whole-brain set, both scans, not summed: (2, 5, n, n), columns counted, real columns."""
    form, run = block.split("_")
    p, very_long = Q.people_of(O, "all"), form != "code"
    with np.load(O / f"{run}.npz") as d:
        full = d[form]
    k, wide, n = np.zeros((2, 5, len(p.rows), len(p.rows))), np.zeros((2, 5)), len(p.rows)
    if not np.isfinite(full).all():  # a column with a missing number would be dropped as flat, not seen
        raise SystemExit(f"R3 FAILS: {block} is not finite")
    for v in range(2):
        x = full[v][p.rows].astype(np.float64)
        for f, (fit, _) in enumerate(p.folds):
            z = x
            if very_long:
                sd = x[fit].std(0)
                on = sd > Q.FLAT
                z = Q.tidy((x[:, on] - x[fit][:, on].mean(0)) / sd[on])
            z = (z - z[fit].mean(0)) / (z[fit].std(0) + 1e-12)
            if very_long:
                z = Q.tidy(z)
            k[v, f], wide[v, f] = z @ z.T, z.shape[1]
    real = wide.copy()
    for v, f in np.argwhere(wide > Q.LONG):
        k[v, f] *= Q.SHORT / wide[v, f]
        wide[v, f] = Q.SHORT
    return k, wide, real


def part(O, block):
    """read384.read_one, both scans side by side; the last layer also with a wider grid for the ridge penalty."""
    import bias304 as F
    import score260

    path = O / "parts" / f"{block}.npz"
    if path.exists():
        return
    t0, p, grid = time.time(), Q.people_of(O, "all"), score260.GRIDS["wide"]
    m = (p.y - p.y.mean(0)) / p.y.std(0)
    k, wide, real = products(O, block)
    ways = {"unread": grid["ridge"]} | ({"wider": WIDE} if block.startswith("last") else {})
    pred, at_end = {w: np.zeros(m.shape) for w in ways}, {w: np.zeros(3) for w in ways}
    both, width = k.sum(0), wide.sum(0)
    if block in BIASED:
        new = O / f"bias_run/local/.{block}.{os.getpid()}.npz"
        np.savez(new, **{f"all_{v}": k[v] for v in range(2)}, **{f"all_{v}_columns": wide[v] for v in range(2)})
        os.replace(new, O / f"bias_run/local/gram_{block}.npz")
    del k
    for f, (fit, out) in enumerate(p.folds):
        kern = Q.kernel_of(both[f], width[f], fit, out, grid)
        for w, ridge in ways.items():
            pred[w][out], best, first = score260.kprime_columns(kern, m[fit], ridge)
            at_end[w] += [np.mean(np.isclose(first, ridge[0])) / 5, np.mean(np.isclose(first, ridge[-1])) / 5, np.mean(best % len(grid["alphas"]) == len(grid["alphas"]) - 1) / 5]
    keep = {w: F.unread(F.weights(int(p.held.sum()), p.seed), m[p.held], x[p.held]) for w, x in pred.items()}
    if not all(np.isfinite(x).all() and x.shape[1] == 265 for x in keep.values()):
        raise SystemExit(f"R3 FAILS: {block} is not finite")
    new = path.with_name(f".{path.stem}.{os.getpid()}.npz")
    np.savez(new, **keep, **{f"end_{w}": x for w, x in at_end.items()}, columns=real.mean())
    os.replace(new, path)
    print(f"ARM {block}: {time.time() - t0:.0f} s", flush=True)


def before(A, kind, key):
    """Stage 371's numbers of a code with both scans: seeds 42, 1, 2; (3, 1001, 253)."""
    import all371 as X
    import ways323 as M

    out = np.full((3, 1001, 253), np.nan)
    for i in range(X.CHUNKS):
        with np.load(A / f"stage371/parts/bias_{GATE[kind]}_side_{i}.npz") as d:
            at = [X.NAMES.index(x) for x in d["names"].astype(str)]
            out[:, :, at] = d["unread"] if key == "unread" else d["bias"][:, list(d["ways"].astype(str)).index(M.GENTLE)]
    assert np.isfinite(out).all()
    return out


def arms(a):
    from joblib import Parallel, delayed

    O, A = a.o, a.adni
    people(O, A)
    (O / "parts").mkdir(exist_ok=True)
    first = [f"code_{k}{s}" for k in GATE for s in SEEDS[:3]]
    Parallel(n_jobs=a.jobs)(delayed(part)(O, b) for b in first)
    far = {k: float(np.abs(np.stack([np.load(O / f"parts/code_{k}{s}.npz")["unread"][:, :253] for s in SEEDS[:3]]) - before(A, k, "unread")).max()) for k in GATE}
    (O / "gate.json").write_text(json.dumps({"R2, largest distance to stage 371 of a measure in a resample": far, "passes": max(far.values()) <= KEEP}, indent=1))
    if not max(far.values()) <= KEEP:
        raise SystemExit(f"R2 FAILS: stage 371's readings do not come out again: {far}")
    Parallel(n_jobs=a.jobs)(delayed(part)(O, b) for b in SETS if b not in first)
    print("ARMS", len(SETS), "gate R2", far, flush=True)


# --- the rules -------------------------------------------------------------------------------------------------------


def over_pairs(x):
    """(pairs, 1 + 1000) -> (1 + 1000,): the mean of the pairs; in each draw the people and the pairs are drawn again, the same pairs in every arm."""
    n = len(x)
    pick = np.random.default_rng([406, n]).integers(0, n, (x.shape[1] - 1, n))
    return np.r_[x[:, 0].mean(), x[pick, np.arange(1, x.shape[1])[:, None]].mean(1)]


ends = R.ends


def word1(lead, pairs):
    if lead[0] >= LINE and lead[1] > 0 and sum(x > 0 for x in pairs) >= 5:
        return "HOLDS"
    return "DOES NOT HOLD" if lead[2] < LINE else "CAN'T TELL"


def word2(change):
    return "YES" if change[1] > 0 else "CAN'T TELL"


def word3(less):
    """Stage 384's words for the bias."""
    return "LESS BIAS" if less[0] >= LINE and less[1] > 0 else "NO GAIN WORTH HAVING" if less[2] < LINE else "CAN'T TELL"


def result(a):
    O, g, gate = a.o, R.weights_of_groups(), json.loads((a.o / "gate.json").read_text())
    if not gate["passes"]:
        raise SystemExit("R2 FAILS")
    names, w = list(g), np.stack(list(g.values()), axis=1)
    arrays, end = {}, {}
    for form in FORMS:
        for kind in KINDS:
            d = [np.load(O / f"parts/{form}_{kind}{s}.npz") for s in SEEDS]
            for way in ("unread", "wider") if form == "last" else ("unread",):
                key = f"{form}_{kind}" + ("_wider" if way == "wider" else "")
                arrays[key] = np.stack([(1 - x[way]) @ w for x in d])  # (6, 1 + 1000, groups)
                end[key] = dict(zip(("ridge smallest", "ridge largest", "kernel penalty largest"), np.mean([x[f"end_{way}"] for x in d], axis=0).round(4).tolist()))
    if not all(np.isfinite(x).all() for x in arrays.values()):
        raise SystemExit("R3 FAILS")
    np.savez(O / "draws.npz", groups=np.array(names), seeds=np.array(SEEDS), **arrays)
    at = names.index(MAIN)
    out = {"gate": gate, "questions": {}, "lead": {}, "change of the lead from the codes": {}, "trained minus untrained": {}, "arms": {}, "at the end of the grid": end}
    for label, c, au in (("partner's step", "c", "a"), ("step 20,000", "ce", "ae")):
        lead = {f: arrays[f"{f}_{c}"] - arrays[f"{f}_{au}"] for f in FORMS}
        lead["last, wider grid"] = arrays[f"last_{c}_wider"] - arrays[f"last_{au}_wider"]
        pairs = lead["p8"][:, 0, at].tolist()
        q1, q2 = ends(over_pairs(lead["p8"][:, :, at])), ends(over_pairs((lead["p8"] - lead["code"])[:, :, at]))
        out["questions"][label] = {"question 1": {"lead": q1, "pairs": pairs, "word": word1(q1, pairs)}, "question 2": {"change": q2, "word": word2(q2)}}
        for f, x in lead.items():
            out["lead"][f"{label}; {f}"] = {n: ends(over_pairs(x[:, :, i])) for i, n in enumerate(names)} | {"pairs": x[:, 0, at].tolist(), "seeds 42, 1, 2": ends(over_pairs(x[:3, :, at])), "seeds 3, 4, 5": ends(over_pairs(x[3:, :, at]))}
            out["change of the lead from the codes"][f"{label}; {f}"] = {n: ends(over_pairs((x - lead["code"])[:, :, i])) for i, n in enumerate(names)}
        for k in (c, au):
            for f in FORMS:
                out["trained minus untrained"][f"{FORMS[f]}, {KINDS[k]}"] = {n: ends(over_pairs((arrays[f"{f}_{k}"] - arrays[f"{f}_u"])[:, :, i])) for i, n in enumerate(names)}
    for key, x in arrays.items():
        out["arms"][key] = {n: ends(over_pairs(x[:, :, i])) for i, n in enumerate(names)} | {"copies": x[:, 0, at].tolist()}
    (O / "result.json").write_text(json.dumps(out, indent=1))
    f3 = lambda v: f"{v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]"
    lines = []
    for label, q in out["questions"].items():
        lines += [f"{label.upper()}: QUESTION 1 {q['question 1']['word']}: {f3(q['question 1']['lead'])}; pairs " + " ".join(f"{x:+.4f}" for x in q["question 1"]["pairs"]), f"   QUESTION 2 {q['question 2']['word']}: {f3(q['question 2']['change'])}"]
    lines += ["", "ARMS, mean of six: " + "; ".join(names)] + [f"  {k:18s} " + " ".join(f"{v[n][0]:.3f}" for n in names) + "  copies " + " ".join(f"{x:.3f}" for x in v["copies"]) + f"  ridge at its smallest {end[k]['ridge smallest']:.2f}" for k, v in out["arms"].items()]
    lines += ["", "LEAD by group"] + [f"  {k}: " + "; ".join(f"{n} {f3(v[n])}" for n in names) + f"; seeds 42 1 2 {f3(v['seeds 42, 1, 2'])}; seeds 3 4 5 {f3(v['seeds 3, 4, 5'])}" for k, v in out["lead"].items()]
    lines += ["", "TRAINED MINUS UNTRAINED"] + [f"  {k}: {f3(v[MAIN])}" for k, v in out["trained minus untrained"].items()]
    text = "\n".join(lines) + "\n"
    (O / "rule.txt").write_text(text)
    print(text + "RESULT " + out["questions"]["partner's step"]["question 1"]["word"], flush=True)


# --- bias ------------------------------------------------------------------------------------------------------------


def bias_one(O, block):
    Q.ARMS[block] = [[block]]
    Q.bias_part(O / "bias_run", block, 0, "side")


def bias(a):
    from joblib import Parallel, delayed

    O = a.o
    if json.loads((O / "result.json").read_text())["questions"]["partner's step"]["question 1"]["word"] != "HOLDS":
        raise SystemExit("question 1 does not hold: no bias test")
    (O / "bias_run/bias").mkdir(parents=True, exist_ok=True)
    first = [f"code_c{s}" for s in SEEDS[:3]]  # stage 371 has these: gate B1 is checked at the end
    Parallel(n_jobs=a.jobs)(delayed(bias_one)(O, b) for b in [*first, *(b for b in BIASED if b not in first)])
    print("BIAS", len(BIASED), flush=True)


def biasresult(a):
    O, g = a.o, Q.groups()
    names, w = list(g), np.stack(list(g.values()), axis=1)
    raw = {b: np.load(O / f"bias_run/bias/{b}_0_side.npz") for b in BIASED}
    far = float(np.abs(np.stack([raw[f"code_c{s}"]["bias"] for s in SEEDS[:3]]) - before(a.adni, "c", "bias"))[:, 0].max())  # amendment 1: all the new people, as stage 384's gate, not every resample
    price = np.stack([x["price"] for x in raw.values()])
    if not far <= Q.KEEP_BIAS or np.abs(price - price[0]).max() > 1e-9:
        raise SystemExit(f"B1 FAILS: stage 371's bias does not come out again ({far:.1e}), or the studies differ")
    arrays = {f"{form}_{kind}_{key}": np.stack([raw[f"{form}_{kind}{s}"][key] @ w for s in SEEDS]) for form in ("p8", "code") for kind in ("c", "a") for key in ("bias", "usual")}
    if not all(np.isfinite(x).all() for x in arrays.values()):
        raise SystemExit("B2 FAILS: not finite")
    np.savez(O / "bias_draws.npz", groups=np.array(names), seeds=np.array(SEEDS), **arrays)
    at = names.index(MAIN)
    out = {"gate B1, largest distance to stage 371": far, "nothing adjusted": float(price[0, 0] @ w[:, at]), "less bias": {}, "arms": {}}
    for key, label in (("bias", "gentler adjustment"), ("usual", "usual adjustment")):
        for form in ("p8", "code"):
            x = arrays[f"{form}_a_{key}"] - arrays[f"{form}_c_{key}"]  # above 0: contrastive leaves less
            v = ends(over_pairs(x[:, :, at]))
            out["less bias"][f"{label}; {FORMS[form]}"] = {"contrastive less by": v, "word": word3(v), "pairs": x[:, 0, at].tolist(), "groups": {n: ends(over_pairs(x[:, :, i])) for i, n in enumerate(names)}}
    out["arms"] = {k: {n: ends(over_pairs(x[:, :, i])) for i, n in enumerate(names)} | {"copies": x[:, 0, at].tolist()} for k, x in arrays.items()}
    (O / "bias.json").write_text(json.dumps(out, indent=1))
    f3 = lambda v: f"{v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]"
    lines = [f"nothing adjusted {out['nothing adjusted']:.3f}; gate B1 {far:.1e}"] + [f"{k}: {v['word']}: {f3(v['contrastive less by'])}; pairs " + " ".join(f"{x:+.4f}" for x in v["pairs"]) for k, v in out["less bias"].items()]
    lines += [f"  {k}: {v[MAIN][0]:.3f} [{v[MAIN][1]:.3f}, {v[MAIN][2]:.3f}]" for k, v in out["arms"].items()]
    lines += [f"  {k} by group: " + "; ".join(f"{n} {f3(x)}" for n, x in v["groups"].items()) for k, v in out["less bias"].items()]
    text = "\n".join(lines) + "\n"
    (O / "bias.txt").write_text(text)
    print(text + "BIAS RESULT", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("arms", "result", "bias", "biasresult"))
    p.add_argument("o", type=Path)
    p.add_argument("--adni", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=8)
    a = p.parse_args()
    {"arms": arms, "result": result, "bias": bias, "biasresult": biasresult}[a.cmd](a)


if __name__ == "__main__":
    import read406b  # so that workers load these functions by name

    read406b.main()

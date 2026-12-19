"""Stage 271's verdicts (rules: causal/stage271/NOTES.md, written 19 Dec 16:05 before any result) from run271.py's
JSON records. Labels only score.

    python score271.py rules RUN_DIR [--summary TXT]
    python score271.py agree RUN_DIR OUT_JSON [--jobs 12]     label-free agreement (described)
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import core271 as K  # noqa: E402

GATE_SHARE, YES, NO, SEEDS_NEEDED = 0.80, 0.80, 0.50, 4
D_OK, D_BAD = -0.10, -0.20
ENC_SEEDS = (166, 167, 168, 169, 170)
HEAD_SEEDS = (0, 1, 2)


def load(run_dir, arm, method, seed):
    p = Path(run_dir) / f"{arm}_{method}_s{seed}.json"
    return json.loads(p.read_text()) if p.exists() else None


def recovered_pairs(run_dir, arm, method):
    """Per pair: True/False (recovered: 2 of 3 head seeds for H, the one fit otherwise) or None (not readable);
    None if the records are missing."""
    seeds = HEAD_SEEDS if method == "H" else HEAD_SEEDS[:1]
    recs = [load(run_dir, arm, method, s) for s in seeds]
    if any(r is None for r in recs):
        return None
    out = []
    for p in range(len(recs[0]["rows"])):
        rows = [r["rows"][p] for r in recs]
        out.append(None if rows[0] is None else K.majority([x["recovered"] for x in rows], 2 if method == "H" else 1))
    return out, recs[0]["truths"]


def shares(flags, truths):
    """a_all over readable pairs, a_U over readable pairs with U not empty."""
    readable = [f for f in flags if f is not None]
    with_u = [f for f, (s, u) in zip(flags, truths) if f is not None and u]
    return (float(np.mean(readable)) if readable else float("nan"), float(np.mean(with_u)) if with_u else float("nan"),
            len(readable), len(with_u))


def recount(run_dir, arm, method, line):
    """Described: pairs recovered (majority as in the rules) if the exclusion line were ``line``; the keep rule as is."""
    seeds = HEAD_SEEDS if method == "H" else HEAD_SEEDS[:1]
    recs = [load(run_dir, arm, method, s) for s in seeds]
    if any(r is None for r in recs):
        return None
    n = 0
    for p, (s, u) in enumerate(recs[0]["truths"]):
        if recs[0]["rows"][p] is None:
            continue
        flags = [not r["rows"][p]["missing"] and all(x[str(f)] < line for x in r["rows"][p]["reads"] for f in u)
                 for r in recs]
        n += K.majority(flags, 2 if method == "H" else 1)
    return n


def verdict_gate(n_recovered, n_pairs):
    return "passes its ceiling" if n_recovered >= GATE_SHARE * n_pairs else "fails its ceiling"


def verdict_shares(per_seed, words):
    """per_seed: list of (a_all, a_U). words: (yes, no)."""
    yes = sum(a >= YES and b >= YES for a, b in per_seed)
    no = sum(a <= NO or b <= NO for a, b in per_seed)
    need = SEEDS_NEEDED if len(per_seed) > 1 else 1
    if yes >= need:
        return words[0]
    if no >= need:
        return words[1]
    return "unresolved"


def verdict_delta(deltas, words):
    """deltas: list of (d_all, d_U) per seed."""
    ok = sum(a >= D_OK and b >= D_OK for a, b in deltas)
    bad = sum(a <= D_BAD or b <= D_BAD for a, b in deltas)
    if ok >= SEEDS_NEEDED:
        return words[0]
    if bad >= SEEDS_NEEDED:
        return words[1]
    return "unresolved"


def kind_label(arm, pair, shared):
    if arm.startswith("C"):
        i, j = pair
        return "with g09" if "g09" in (i, j) else "with g10" if "g10" in (i, j) else "others"
    return K.kind_of(shared)


def breakdown(run_dir, arm, method, seed=0):
    """Described: per pair kind, recovered/readable; factors missing and leaking (head seed ``seed``)."""
    r = load(run_dir, arm, method, seed)
    if r is None:
        return None
    kinds, miss, leak, excl = Counter(), Counter(), Counter(), []
    rec = Counter()
    for pair, (s, u), row in zip(r["pairs"], r["truths"], r["rows"]):
        if row is None:
            continue
        k = kind_label(arm, pair, s)
        kinds[k] += 1
        rec[k] += row["recovered"]
        for f in row["missing"]:
            miss[K.NAMES[int(f)]] += 1
        for f in row["leaking"]:
            leak[K.NAMES[int(f)]] += 1
        for f in u:
            excl.append(max(x[str(f)] for x in row["reads"]))
    excl = np.array(excl)
    return {"kinds": {k: f"{rec[k]}/{kinds[k]}" for k in sorted(kinds)}, "missing": dict(miss), "leaking": dict(leak),
            "exclusion_reads": None if not len(excl) else {
                "median": float(np.median(excl)), "p90": float(np.percentile(excl, 90)), "max": float(excl.max()),
                "share_at_or_above_.05": float(np.mean(excl >= 0.05)), "share_at_or_above_.10": float(np.mean(excl >= 0.10))},
            "loss_median": None if not any(row and row.get("loss") is not None for row in r["rows"]) else
            float(np.median([row["loss"] for row in r["rows"] if row and row.get("loss") is not None]))}


def rules(run_dir, summary=None):
    lines, report = [], {}
    say = lines.append
    say("stage 271: pairwise heads between parcels' frozen codes (rules: NOTES.md, 19 Dec 16:05)")
    gate = {}
    for method in ("H", "L"):
        got = recovered_pairs(run_dir, "O", method)
        if got is None:
            say(f"G271 {method}: not run")
            continue
        flags, truths = got
        n = sum(f for f in flags if f is not None)
        readable = sum(f is not None for f in flags)
        gate[method] = verdict_gate(n, readable)
        report[f"G271_{method}"] = {"recovered": n, "readable": readable, "verdict": gate[method]}
        say(f"G271 {method} (oracle): {n} of {readable} pairs recovered: {gate[method]}")
        say(f"   described: with a .05 exclusion line {recount(run_dir, 'O', method, 0.05)} of {readable}")
        say(f"   described: {json.dumps(breakdown(run_dir, 'O', method))}")
    for method in ("I", "F"):
        b = breakdown(run_dir, "O", method)
        if b is not None:
            say(f"   described O {method}: {json.dumps(b)}")
    for method in ("H", "L"):
        if gate.get(method) != "passes its ceiling":
            say(f"R271 / R271p / R271n / R271m {method}: not read ({method} {gate.get(method, 'not run')})")
            continue
        base = {}
        per_seed = []
        for s in ENC_SEEDS:
            got = recovered_pairs(run_dir, f"C{s}", method)
            if got is None:
                continue
            a_all, a_u, n_r, n_u = shares(*got)
            base[s] = (a_all, a_u)
            per_seed.append((a_all, a_u))
            say(f"R271 {method} seed {s}: a_all {a_all:.3f} ({n_r} readable), a_U {a_u:.3f} ({n_u} with U); "
                f"described: {recount(run_dir, f'C{s}', method, 0.05)} pairs with a .05 exclusion line")
            if method == "H":
                for m2 in ("I", "F"):
                    got2 = recovered_pairs(run_dir, f"C{s}", m2)
                    if got2 is not None:
                        b_all, b_u, _, _ = shares(*got2)
                        say(f"   described {m2} seed {s}: a_all {b_all:.3f}, a_U {b_u:.3f}")
        if len(per_seed) == len(ENC_SEEDS):
            v = verdict_shares(per_seed, ("the method recovers the codes' intersections", "it does not"))
            report[f"R271_{method}"] = {"per_seed": base, "verdict": v}
            say(f"R271 {method}: {v}")
        for s in ENC_SEEDS[:1]:
            for m2 in (method, "I", "F") if method == "H" else (method,):
                b = breakdown(run_dir, f"C{s}", m2)
                if b is not None:
                    say(f"   described C{s} {m2}: {json.dumps(b)}")
        got = recovered_pairs(run_dir, "P", method)
        if got is not None:
            a_all, a_u, n_r, n_u = shares(*got)
            v = verdict_shares([(a_all, a_u)], ("the method recovers the scans' intersections", "it does not"))
            report[f"R271p_{method}"] = {"a_all": a_all, "a_U": a_u, "verdict": v}
            say(f"R271p {method}: a_all {a_all:.3f} ({n_r}), a_U {a_u:.3f} ({n_u}): {v}")
            say(f"   described: with a .05 exclusion line {recount(run_dir, 'P', method, 0.05)} of {n_r}")
            say(f"   described: {json.dumps(breakdown(run_dir, 'P', method))}")
        for tag, rule, words in (("Cn", "R271n", ("holds at ADNI's number of people", "does not")),
                                 ("Cm", "R271m", ("survives remixing", "does not"))):
            deltas = []
            for s in ENC_SEEDS:
                got = recovered_pairs(run_dir, f"{tag}{s}", method)
                if got is None or s not in base:
                    continue
                a_all, a_u, _, _ = shares(*got)
                deltas.append((a_all - base[s][0], a_u - base[s][1]))
                say(f"{rule} {method} seed {s}: a_all {a_all:.3f} (delta {a_all - base[s][0]:+.3f}), "
                    f"a_U {a_u:.3f} (delta {a_u - base[s][1]:+.3f})")
            if len(deltas) == len(ENC_SEEDS):
                v = verdict_delta(deltas, words)
                report[f"{rule}_{method}"] = {"deltas": deltas, "verdict": v,
                                              "with_R271": report.get(f"R271_{method}", {}).get("verdict")}
                say(f"{rule} {method}: {v} (quoted with R271: {report.get(f'R271_{method}', {}).get('verdict')})")
    text = "\n".join(lines) + "\n"
    print(text)
    if summary:
        Path(summary).write_text(text)
        Path(summary).with_suffix(".json").write_text(json.dumps(report, indent=1, default=str))
    return report


def agree(run_dir, out, jobs):
    """Described, label-free: head seed 1's side-A T1 code read from head seed 0's (H, C166), and C166's from C167's
    (H, head seed 0), per pair: mean and worst unit R2."""
    from joblib import Parallel, delayed

    run_dir = Path(run_dir)

    def pairs_of(a, b):
        x, y = np.load(run_dir / a), np.load(run_dir / b)
        keys = sorted(set(x.files) & set(y.files), key=lambda k: int(k[1:]))
        return [(k, x[k].astype(np.float64), y[k].astype(np.float64)) for k in keys]

    def one(k, src, dst):
        r2 = K.kernel_r2_multi(src, dst)
        return k, float(r2.mean()), float(r2.min())

    report = {}
    for name, a, b in (("head_seed", "C166_H_s0_sideA_T1.npz", "C166_H_s1_sideA_T1.npz"),
                       ("encoder_seed", "C167_H_s0_sideA_T1.npz", "C166_H_s0_sideA_T1.npz"),
                       ("oracle_head_seed", "O_H_s0_sideA_T1.npz", "O_H_s1_sideA_T1.npz")):
        if not (run_dir / a).exists() or not (run_dir / b).exists():
            continue
        res = Parallel(n_jobs=jobs)(delayed(one)(k, s, d) for k, s, d in pairs_of(a, b))
        means, worst = [r[1] for r in res], [r[2] for r in res]
        report[name] = {"pairs": len(res), "mean_median": float(np.median(means)), "worst_median": float(np.median(worst)),
                        "worst_min": float(np.min(worst))}
        print(name, report[name])
    Path(out).write_text(json.dumps(report, indent=1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("rules", "agree"))
    p.add_argument("run_dir")
    p.add_argument("out", nargs="?")
    p.add_argument("--summary")
    p.add_argument("--jobs", type=int, default=12)
    a = p.parse_args()
    if a.what == "rules":
        rules(a.run_dir, a.summary)
    else:
        agree(a.run_dir, a.out, a.jobs)


if __name__ == "__main__":
    main()

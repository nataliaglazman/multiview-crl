"""Stage 204 (rules in causal/stage204/NOTES.md, written 14 Dec before this code or any result): the 2 mm uniform-batch
seeds' agreement (stage 184's a) at every 2,000 steps, from stage 193's checkpoint exports, with rules E and L.

  python agree_curve.py score OUT.json --exports DIR --score193 JSON      # cluster, CPU: aggregates only
  python agree_curve.py rules SCORE.json --score193 JSON [--summary TXT]  # PC

Stage 184's measure comes through stage 202's copies of seed_stability.py and batches.py (unchanged; on PYTHONPATH):
five folds, 1,000 subject resamples shared by every step, the kernel readout, views averaged. Everything written is an
aggregate over subjects.
"""

import argparse
import json
from pathlib import Path

import numpy as np

STEPS = tuple(range(2000, 20001, 2000))
FINAL = STEPS[-1]
SEEDS = (42, 1, 2)
U_RUN = "adni_n4_96_uniform_predict1_c20_20k_j3_s{}"
R_RUN = "adni_n4_96_codebatch_predict1_c20_20k_j3_r189_s42"
GATE_R = 0.7238850097627647  # stage 189's U, kernel a, median over its six ordered pairs (causal/stage189/score.json)
GATE_R_TOL = 0.005
MARGIN = 0.03  # stage 184's null
LATE = 16000  # rule E: s* at or before this step


def ckpt(run, step):
    return f"{run}_step{step:05d}"  # stage 193's names


def stopping_steps(score193):
    """Rule L: each U seed's step (of STEPS) with the lowest held-out InfoNCE in its own log."""
    ev = json.loads(Path(score193).read_text())["evaluations"]
    out = {}
    for s in SEEDS:
        rows = [r for r in ev[f"u_s{s}"] if r["step"] in STEPS and r.get("heldout_loss") is not None]
        if len(rows) != len(STEPS):
            raise SystemExit(f"seed {s}: {len(rows)} evaluation lines at the checkpoint steps, not {len(STEPS)}")
        out[s] = min(rows, key=lambda r: (r["heldout_loss"], r["step"]))["step"]
    return out


def groups(exports, s_l):
    """group -> {label: export}: each step's three U seeds and R (described), and L: each seed at its own s_L."""
    ex = Path(exports)
    out = {}
    for st in STEPS:
        g = {f"U_s{s}": ex / f"{ckpt(U_RUN.format(s), st)}.npz" for s in SEEDS}
        g["R_s42"] = ex / f"{ckpt(R_RUN, st)}.npz"
        out[str(st)] = g
    out["L"] = {f"U_s{s}": ex / f"{ckpt(U_RUN.format(s), s_l[s])}.npz" for s in SEEDS}
    return out


def shared(rec, cut):
    return float(np.mean([sum(x >= cut for x in rec[v]["kernel"]["spectrum"]) for v in rec]))


def score(out, exports, score193):
    import batches as B
    import seed_stability as S

    s_l = stopping_steps(score193)
    result = {"stopping_steps": {str(k): v for k, v in s_l.items()}, "groups": {}}
    n_ref = None
    for name, paths in groups(exports, s_l).items():
        codes, missing, (n_tr, n_new) = B.load(paths)
        if any(k.startswith("U_") for k in missing):
            raise SystemExit(f"gate T: group {name} misses {missing}")
        whole = {k: np.concatenate(v, axis=1) for k, v in codes.items()}
        n = n_tr + n_new
        if n_ref is None:
            n_ref = (n_tr, n_new)
        elif (n_tr, n_new) != n_ref:
            raise SystemExit(f"gate T: group {name} has {(n_tr, n_new)} subjects, not {n_ref}")
        us = [k for k in whole if k.startswith("U_")]
        plan = {i: [j for j in us if j != i] for i in us}
        if "R_s42" in whole:
            plan["R_s42"] = us
        pairs, boots, _ = S.plan_pairs(whole, plan, S.fold_list(n), S.counts_of(n), S.READOUTS)
        within = {k: v for k, v in pairs.items() if k[0] in us}
        samples = np.median(np.stack([boots[k] for k in within]), 0)
        rec = {"pairs": len(within), "missing": missing,
               "a": float(np.median([S.view_mean(r, "kernel") for r in within.values()])),
               "a_linear": float(np.median([S.view_mean(r, "linear") for r in within.values()])),
               "P": float(np.median([S.view_mean(r, "kernel", "P") for r in within.values()])),
               "shared_5": float(np.median([shared(r, 0.5) for r in within.values()])),
               "shared_9": float(np.median([shared(r, 0.9) for r in within.values()])),
               "samples": [round(float(x), 6) for x in samples]}
        onto = [S.view_mean(r, "kernel") for (i, j), r in pairs.items() if i == "R_s42"]
        if onto:
            rec["R_onto_U"] = float(np.median(onto))
        result["groups"][name] = rec
        result["subjects"] = {"train": n_tr, "new": n_new}
        Path(out).write_text(json.dumps(result, indent=1))
        print(f"group {name}: a {rec['a']:.4f} (linear {rec['a_linear']:.4f}), shared .5/.9 {rec['shared_5']:.1f} / "
              f"{rec['shared_9']:.1f}", flush=True)
    print(f"SCORE {out}", flush=True)


def interval(point, samples):
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return {"point": float(point), "lo": float(lo), "hi": float(hi)}


def rule_e(groups_):
    a = {st: groups_[str(st)]["a"] for st in STEPS}
    smp = np.stack([np.asarray(groups_[str(st)]["samples"]) for st in STEPS])  # (steps, resamples)
    s_star = max(STEPS, key=lambda st: a[st])
    d = interval(a[s_star] - a[FINAL], smp.max(0) - smp[STEPS.index(FINAL)])  # s* chosen again in each resample
    if d["point"] >= MARGIN and d["lo"] > 0 and s_star <= LATE:
        verdict = "agreement falls late"
    elif d["point"] < MARGIN:
        verdict = "level"
    else:
        verdict = "unresolved"
    return {"s_star": s_star, "delta_E": d, "verdict": verdict}


def rule_l(groups_):
    smp_l, smp_f = np.asarray(groups_["L"]["samples"]), np.asarray(groups_[str(FINAL)]["samples"])
    d = interval(groups_["L"]["a"] - groups_[str(FINAL)]["a"], smp_l - smp_f)
    if d["point"] >= MARGIN and d["lo"] > 0:
        verdict = "stopping on held-out loss helps agreement"
    elif abs(d["point"]) < MARGIN:
        verdict = "no help"
    else:
        verdict = "unresolved"
    return {"delta_L": d, "verdict": verdict}


def reading(e, l):
    if e["verdict"] == "agreement falls late" and l["verdict"].startswith("stopping"):
        return "E falls late, L helps: keep the checkpoint at the held-out minimum (anatomy there must be checked)"
    if e["verdict"] == "agreement falls late" and l["verdict"] == "no help":
        return "E falls late, L no help: an earlier code agrees more, but no label-free signal finds it"
    if e["verdict"] == "level":
        return "E level: when training stops does not change the seeds' agreement"
    return "described as it comes"


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def rules(score_path, score193, summary_path=None):
    sc = json.loads(Path(score_path).read_text())
    g = sc["groups"]
    s193 = json.loads(Path(score193).read_text())
    gate_r = abs(g[str(FINAL)]["a"] - GATE_R) <= GATE_R_TOL
    gate_t = all(str(st) in g and g[str(st)]["pairs"] == 6 for st in STEPS) and g.get("L", {}).get("pairs") == 6
    lines = ["Stage 204: the 2 mm uniform-batch seeds' agreement over training (stage 193's checkpoint exports)", "",
             f"gate R: a at {FINAL} {g[str(FINAL)]['a']:.4f} against stage 189's {GATE_R:.4f} (tolerance {GATE_R_TOL}): "
             + ("PASSES" if gate_r else "FAILS"),
             f"gate T: every step's six U pairs and L's present: {'PASSES' if gate_t else 'FAILS'}"]
    out = {"gates": {"R": gate_r, "T": gate_t}}
    if gate_r and gate_t:
        e, l = rule_e(g), rule_l(g)
        out.update({"E": e, "L": l, "reading": reading(e, l)})
        d, dl = e["delta_E"], l["delta_L"]
        lines += ["", f"RULE E: {e['verdict'].upper()} (s* {e['s_star']}; Δ_E {d['point']:+.4f} [{d['lo']:+.4f}, "
                      f"{d['hi']:+.4f}], s* chosen again in each resample; margin {MARGIN})",
                  f"RULE L: {l['verdict'].upper()} (stopping steps {sc['stopping_steps']}; Δ_L {dl['point']:+.4f} "
                  f"[{dl['lo']:+.4f}, {dl['hi']:+.4f}])", f"READING: {out['reading']}"]
    else:
        lines += ["", "A gate fails: nothing is read."]
    mem, whole = s193.get("memorisation", {}), s193.get("whole", {}).get("M", {})
    lines += ["", "described, by step: a [95%] | a linear | P | directions shared at .5 / .9 | R onto U | "
                  "own-part drop (median of seeds, stage 193) | anatomy M all (stage 193)"]
    drops, curve = [], []
    for st in STEPS:
        r = g[str(st)]
        lo, hi = np.percentile(r["samples"], [2.5, 97.5])
        seeds = mem.get(str(st), {}).get("seeds", {})
        drop = float(np.median([v["own"]["drop"] for v in seeds.values()])) if seeds else float("nan")
        m = whole.get(f"u{st:05d}", {}).get("all", {}).get("point", float("nan"))
        drops.append(drop)
        curve.append(r["a"])
        lines.append(f"  {st:6d}  {r['a']:.4f} [{lo:.4f}, {hi:.4f}] | {r['a_linear']:.4f} | {r['P']:.4f} | "
                     f"{r['shared_5']:.1f} / {r['shared_9']:.1f} | {r.get('R_onto_U', float('nan')):.4f} | "
                     f"{drop:.3f} | {m:.4f}")
    ok = [i for i, x in enumerate(drops) if np.isfinite(x)]
    if len(ok) >= 3:
        rho = spearman([curve[i] for i in ok], [drops[i] for i in ok])
        out["spearman_a_drop"] = rho
        lines.append(f"  rank correlation of a with the own-part drop over steps: {rho:+.2f}")
    text = "\n".join(lines) + "\n"
    print(text, end="")
    if summary_path:
        Path(summary_path).write_text(text)
    Path(score_path).with_name("rules.json").write_text(json.dumps(out, indent=1))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("out")
    s.add_argument("--exports", required=True)
    s.add_argument("--score193", required=True)
    r = sub.add_parser("rules")
    r.add_argument("score")
    r.add_argument("--score193", required=True)
    r.add_argument("--summary")
    a = ap.parse_args()
    if a.cmd == "score":
        score(a.out, a.exports, a.score193)
    else:
        rules(a.score, a.score193, a.summary)


if __name__ == "__main__":
    main()

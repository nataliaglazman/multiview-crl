"""Stage 246's shared statistics and rules (rules in causal/stage246/NOTES.md, written 17 Dec 2026 before this code and
before any result). Agreement on the new subjects per arm (stage 233's a_new, s, w, a_new - s and s / w, through stage
219's recon_check pairs and stage 233's ratio), each arm's deltas against the reference with intervals from the shared
resamples (D_A, D_s, D_R), the margins from the two-arm simulation, and rules A, R and M. sim246.py (PC) and score246.py
(cluster) both import it, so the simulation and the scorer read one statistic. Torch-free.
"""

import numpy as np

import recon_check as RC
import seed_stability as S

READOUT = RC.READOUT  # "kernel": K'
FLOORS = {"m_A": 0.03, "m_s": 0.03, "m_R": 0.02, "m_M": 0.01}
QUANTILE = 95
POWER = 0.8
M_J = 0.01  # rule J on B: stage 240's margin, both tables
WORDS = {"A": ("more", "level", "less"), "R": ("higher", "level", "lower"), "M": ("more", "level", "less")}
READINGS = {
    "pin": "more people pin down more of each code: the seeds agree more and share more of what they carry over; more "
    "data is a remedy for seed instability",
    "grow": "more people grow what every seed carries over, but not the share each holds alone: that share is set by the "
    "objective, not the number of people, up to about 2,800; joining runs (stage 240) stays the remedy",
    "own": "with more people, from other cohorts, each seed keeps more of its own",
    "none": "these people do not raise agreement on ADNI's new subjects (plain explanations first: cohorts and scanners, "
    "passes per person)",
    "described": "described",
}


def summary(point, samples):
    lo, hi = np.nanpercentile(samples, [2.5, 97.5])
    return {"point": float(point), "lo": float(lo), "hi": float(hi)}


def stats_of(pairs, boots, arms, ref):
    """Per arm a_new, s, w (described), a_new - s and s / w; each other arm's D_A, D_s and D_R against ref."""
    sets = {x: RC.cross_sets(pairs, boots, x) for x in arms}
    out, ratios = {"arms": {}, "deltas": {}}, {}
    for x, st in sets.items():
        if not st["s"][0] or not st["w"][0]:
            continue
        row = {k: RC.described(p) for k, (p, _) in st.items()}
        b_new, b_s, b_w = (RC.boot_median(st[k][1]) for k in ("a_new", "s", "w"))
        row["scan_specific"] = summary(row["a_new"]["median"] - row["s"]["median"], b_new - b_s)
        row["s_over_w"] = RC.ratio(row["s"]["median"], row["w"]["median"], b_s, b_w)
        ratios[x] = (row["s"]["median"] / row["w"]["median"], b_s / np.where(np.abs(b_w) > 1e-9, b_w, np.nan))
        out["arms"][x] = row
    if ref not in out["arms"]:
        return out
    for x in out["arms"]:
        if x == ref:
            continue
        out["deltas"][x] = {
            "A": S.compare(*sets[x]["a_new"], *sets[ref]["a_new"], readout=READOUT),
            "s": S.compare(*sets[x]["s"], *sets[ref]["s"], readout=READOUT),
            "R": summary(ratios[x][0] - ratios[ref][0], ratios[x][1] - ratios[ref][1]),
        }
    return out


def agreement(codes_new, arms, ref, folds, counts, log=None):
    """codes_new: {"ARM_sSEED": (2, n, d)} on the new subjects (views T1, FLAIR)."""
    labels = list(codes_new)
    pairs, boots, _ = S.plan_pairs(RC.with_swaps(codes_new), RC.cross_plan(labels, arms), folds, counts, S.READOUTS,
                                   log=log)
    return stats_of(pairs, boots, arms, ref)


def verdict(d, m, rule):
    up, level, down = WORDS[rule]
    if d["point"] >= m and d["lo"] > 0:
        return up
    if abs(d["point"]) < m:
        return level
    if d["point"] <= -m and d["hi"] < 0:
        return down
    return "described"


def reading(a, r):
    if a == "more" and r == "higher":
        return READINGS["pin"]
    if a == "more" and r == "level":
        return READINGS["grow"]
    if r == "lower":
        return READINGS["own"]
    if a in ("level", "less"):
        return READINGS["none"]
    return READINGS["described"]


def margins(null):
    """null: draws, each {"deltas": {"A", "s", "R"}, "M": {table: delta}} (points). The margins and the null's
    95th percentiles."""
    q = {}
    for key, name in (("A", "m_A"), ("s", "m_s"), ("R", "m_R")):
        q[name] = float(np.percentile([abs(d["deltas"][key]["point"]) for d in null], QUANTILE))
    for table in ("whole", "own"):
        q[f"m_M_{table}"] = float(np.percentile([abs(d["M"][table]["point"]) for d in null], QUANTILE))
    m = {k: max(FLOORS[k], v) for k, v in q.items() if k in FLOORS}
    m.update({k: max(FLOORS["m_M"], v) for k, v in q.items() if k.startswith("m_M_")})
    return {"q95": q, "margins": m}


def rates(draws, m):
    """Share of draws reading each verdict, per rule (rule M per table)."""
    out = {}
    for rule, key, mk in (("A", "A", "m_A"), ("R", "R", "m_R")):
        v = [verdict(d["deltas"][key], m[mk], rule) for d in draws]
        out[rule] = {w: v.count(w) / len(v) for w in sorted(set(v))}
    for table in ("whole", "own"):
        v = [verdict(d["M"][table], m[f"m_M_{table}"], "M") for d in draws]
        out[f"M_{table}"] = {w: v.count(w) / len(v) for w in sorted(set(v))}
    return out

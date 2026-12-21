"""Stage 290 (rules in causal/stage290/NOTES.md, written 21 Dec 12:37 before this code, any export or result): with
early stopping (stage 267's rule on stage 276's saved checkpoints), do the AMIGO people help scan-only E512 memorise
less? A2_stop against stage 272's R_stop (2 mm), A1_stop against R1_stop (1 mm). No training.

  python score290.py curves ADNI OUT                                                                 # cluster
  python score290.py stop OUT ARM SEED                                                               # cluster
  python score290.py score OUT --adni DIR --bank2 DIR --anchors CSV --freesurfer CSV --manifest CSV   # cluster, CPU
  python score290.py rules SCORE [--summary TXT] [--json JSON]                                        # PC

The measures are stage 276's (stage 267's), unchanged: memorisation (stage 188's measure through stage 222's
memorisation.py on each 512-unit code's top 20 components, seeds260.reduced_codes), seed agreement (stage 184's top-20
a through stage 222's seed_stability.py, described) and anatomy (stage 187's readout through stage 251's calls,
held-out M, described). Stage 276's score276.py with stage 272's stopping rule, adapted.

Run with PYTHONPATH=<stage260>:<stage222>:<stage251>:<stage187>[:<stage90>]:<stage root>:<stage290>:<shim>:.
Everything written is an aggregate over people.
"""

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np

SEEDS = (42, 1, 2)
R_RUN = "adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_s{}"
RUN = {"A2": "adni_n4_96_codebatch_predict0_c512_48k_j3_aeenc_scanonly_amigo_s{}",
       "R1": "adni_n4_192_codebatch_predict0_c512_20k_j3_aeenc5_scanonly_s{}",
       "A1": "adni_n4_192_codebatch_predict0_c512_48k_j3_aeenc5_scanonly_amigo_s{}"}
LAST = {"R": 20000, "A2": 48000, "R1": 20000, "A1": 48000}
EVERY = 2000
R_STOPS = {42: 8000, 1: 16000, 2: 8000}  # stage 272's stopping points (gate S)
STOPPED = {"A2stop": "A2", "R1stop": "R1", "A1stop": "A1"}  # side -> arm, exported here
FIXED = {  # described sides: side -> export, relative to the cluster checkout's adni/ folder
    "R": f"stage267/exports/{R_RUN}.npz",
    "A2_48k": "stage276/exports/" + RUN["A2"].replace("_s{}", "_s{}_step48k") + ".npz",
    "R1": "stage276/exports/" + RUN["R1"].replace("_s{}", "_s{}_step20k") + ".npz",
    "A1_48k": "stage276/exports/" + RUN["A1"].replace("_s{}", "_s{}_step48k") + ".npz",
}
RSTOP = "stage272/exports_ckpt/" + R_RUN.replace("_s{}", "_s{seed}_step{k}k") + ".npz"
STOP_EXPORT = "stage290/exports/{run}_step{k}k.npz"
X_SEED = 42  # gate X: R1 seed 42 at 20,000 exported again here on the CPU, against stage 276's GPU export
X_EXPORT = "stage290/exports_x/" + RUN["R1"].format(X_SEED) + "_step20k.npz"
GROUPS = {"2mm": ("Rstop", "A2stop", "R", "A2_48k"), "1mm": ("R1stop", "A1stop", "R1", "A1_48k")}
REF_OF = {"A2stop": "Rstop", "A1stop": "R1stop"}
RESOLUTION = {"2mm": ("A2stop", "Rstop"), "1mm": ("A1stop", "R1stop")}
EARLY = (("R1stop", "R1"), ("A2stop", "A2_48k"), ("A1stop", "A1_48k"))  # described: what early stopping changes
CELLS = (("A2stop", "Rstop"), ("A2stop", "A2_48k"), ("A1stop", "R1stop"), ("R1stop", "R1"), ("A1stop", "A1_48k"))
TABLES = ("whole", "own")
REDUCED = 20
D_STAR = 0.027  # stage 188's family-wise null drop
MARGIN_B = 0.08  # stage 188's simulation, as stages 266, 267 and 276 used it
TOL = 0.002
ROUNDED = 5e-4  # the log prints the held-out loss to three decimals
X_TOL = 1e-3
MIN_SEEDS = 2
N_PEOPLE = 1552
GATE_G = {"Rstop": {42: 0.17980854780247296, 1: 0.2349713027271636, 2: 0.11299987436583503},  # stage 272's score
          "R1": {42: 0.345027805253253, 1: 0.34521197170196927, 2: 0.32397465962600813}}  # stage 276's score
LOGGED = re.compile(r"^step +(\d+) val top-1 .*held-out loss ([0-9.]+)")


def seed_of(label):
    return int(label.rsplit("_s", 1)[1])


def side_of(label):
    return label.rsplit("_s", 1)[0]


def labels_of(labels, side):
    return [k for k in labels if side_of(k) == side]


def run_of(arm, seed):
    return (R_RUN if arm == "R" else RUN[arm]).format(seed)


# --- the stopping rule (stage 267's, as stage 272 applied it) --------------------------------------------------------


def curve_of(report):
    """The run's validation curve from its report.json history: every evaluation's held-out loss."""
    history = json.loads(Path(report).read_text())["history"]
    return [{"step": int(r["step"]), "heldout_loss": float(r["heldout"]["heldout_loss"])} for r in history]


def checkpoints(last):
    return tuple(range(EVERY, last + 1, EVERY))


def complete(curve, last):
    """Every evaluation from 0 to the run's last step, every 2,000, each finite."""
    return (sorted(r["step"] for r in curve) == [0, *checkpoints(last)]
            and all(np.isfinite(r["heldout_loss"]) for r in curve))


def stopping_point(curve, last):
    """Among checkpoints 2,000 to the last step, the lowest held-out loss, the earlier on a tie (never step 0)."""
    rows = [(float(r["heldout_loss"]), int(r["step"])) for r in curve if r["step"] in checkpoints(last)]
    return min(rows)[1] if rows else None


def logged(text):
    """The training log's three-decimal held-out loss per evaluation (the last line for a step)."""
    out = {}
    for line in text.splitlines():
        if m := LOGGED.match(line):
            out[int(m[1])] = float(m[2])
    return out


def log_agrees(curve, values):
    """Every evaluation's full-precision held-out loss is within .0005 of the log's three-decimal value."""
    return all(r["step"] in values and abs(values[r["step"]] - r["heldout_loss"]) <= ROUNDED + 1e-9 for r in curve)


def curves(adni, out):
    """Each run's curve and stopping point; gate S's checks. Writes OUT/curves/*.json and OUT/stops.json."""
    adni, out = Path(adni), Path(out)
    (out / "curves").mkdir(parents=True, exist_ok=True)
    stops, checks = {}, {}
    for arm in ("R", "A2", "R1", "A1"):
        stops[arm] = {}
        for s in SEEDS:
            run = run_of(arm, s)
            if arm == "R":
                curve = json.loads((adni / f"stage272/curves/R_s{s}.json").read_text())["curve"]
                curve = [{"step": int(r["step"]), "heldout_loss": float(r["heldout_loss"])} for r in curve]
            else:
                curve = curve_of(adni / f"runs/{run}/report.json")
            values = logged((adni / f"logs/{run}.log").read_text(errors="replace"))
            stop = stopping_point(curve, LAST[arm])
            checks[f"{arm}_s{s}"] = {"evaluations": len(curve), "complete": complete(curve, LAST[arm]),
                                     "log_agrees": log_agrees(curve, values), "stop": stop}
            stops[arm][str(s)] = stop
            (out / f"curves/{arm}_s{s}.json").write_text(json.dumps({"run": run, "curve": curve}, indent=1))
            print(f"curve {arm} s{s}: {len(curve)} evaluations, complete {checks[f'{arm}_s{s}']['complete']}, "
                  f"log agrees {checks[f'{arm}_s{s}']['log_agrees']}, stopping point {stop}", flush=True)
    reproduced = all(stops["R"][str(s)] == R_STOPS[s] for s in SEEDS)
    result = {"stops": stops, "checks": checks, "r_stops_reproduced": reproduced}
    (out / "stops.json").write_text(json.dumps(result, indent=1))
    print(f"stops {json.dumps(stops)}; stage 272's R stops reproduced: {reproduced}", flush=True)
    return result


# --- exports ---------------------------------------------------------------------------------------------------------


def all_codes(path):
    with np.load(path) as d:
        return np.concatenate([d[f"code_{s}"] for s in ("train", "val", "test")], axis=1)


def all_ids(path):
    with np.load(path) as d:
        return np.concatenate([d[f"ids_{s}"] for s in ("train", "val", "test")]).astype(str)


def export_check(path, step, ref_ids):
    """The export records its checkpoint's step, holds the 1,552 people in R's order, all finite."""
    with np.load(path) as d:
        meta = json.loads(str(d["meta"]))
    codes, ids = all_codes(path), all_ids(path)
    out = {"step": int(meta["step"]), "people": int(codes.shape[1]), "finite": bool(np.isfinite(codes).all()),
           "order": bool(len(ids) == len(ref_ids) and (ids == ref_ids).all())}
    out["ok"] = bool(out["step"] == step and out["people"] == N_PEOPLE and out["finite"] and out["order"])
    return out


def gate_x(path, reference):
    """The CPU re-export against stage 276's GPU export: largest absolute difference over the code's SD."""
    x, y = all_codes(path), all_codes(reference)
    if x.shape != y.shape:
        return {"shape": [list(x.shape), list(y.shape)], "passes": False}
    sd = float(y.std())
    largest = float(np.abs(x - y).max())
    same_ids = bool((all_ids(path) == all_ids(reference)).all())
    return {"largest": largest, "sd": sd, "ratio": largest / sd, "same_ids": same_ids,
            "passes": bool(largest <= X_TOL * sd and same_ids)}


# --- memorisation, agreement and anatomy (cluster; stage 276's functions with this stage's sides) --------------------


def memorised(codes, sides, n_train):
    import memorisation as M
    import seeds260

    labels = M.fold_labels(n_train)
    present = [s for s in sides if labels_of(codes, s)]
    red = seeds260.reduced_codes(codes, present, n_train)
    out = {}
    for side in present:
        rows = {seed_of(k): r for k, r in red.items() if side_of(k) == f"{side}pc{REDUCED}"}
        if len(rows) < MIN_SEEDS:
            continue
        t = time.time()
        out[side] = M.measure({s: (r[:, :n_train], r[:, n_train:]) for s, r in rows.items()}, labels)
        for seed, r in out[side].items():
            print(M.seed_line(f"{side} seed {seed}", r), flush=True)
        print(f"memorisation {side}: {time.time() - t:.0f} s", flush=True)
    return out


def agreement(codes, sides, n_train):
    import seed_stability as S
    import seeds260

    labels = [k for k in codes if side_of(k) in sides]
    present = [s for s in sides if len(labels_of(labels, s)) >= MIN_SEEDS]
    plan = {}
    for side in present:
        mine = labels_of(labels, side)
        for i in mine:
            plan[i] = [f"{side}pc{REDUCED}_s{seed_of(j)}" for j in mine if j != i]
    whole = {k: np.concatenate(codes[k], axis=1) for k in labels}
    n = next(iter(whole.values())).shape[1]
    allcodes = {**whole, **seeds260.reduced_codes(codes, present, n_train)}
    pairs, boots, _ = S.plan_pairs(allcodes, plan, S.fold_list(n), S.counts_of(n), S.READOUTS, log=True)
    wp, wb = seeds260.within(pairs, boots)
    cells = {f"{x}-{y}": S.comparison(wp, wb, x, y) for x, y in CELLS if x in present and y in present}
    pr = {k: seeds260.participation(whole[k], n_train) for k in labels}
    return {"cells": cells, "participation": pr}


def arm_stats(r2, boot, r2h, booth, readable, sides):
    import score251
    import width as W

    out = {"readable": int(readable.sum()), "M": {}, "seeds": {}, "diffs": {}}
    per = {}
    for side in sides:
        labs = [f"{side}_s{s}" for s in SEEDS if f"{side}_s{s}" in r2]
        if not labs:
            continue
        per[side] = (W.per_measure(r2, boot, labs), W.per_measure(r2h, booth, labs))
        (p, s), (q, t) = per[side]
        out["M"][side] = {"seeds": len(labs), "all": score251.summary(p[readable].mean(), s[:, readable].mean(1)),
                          "heldout": score251.summary(q[readable].mean(), t[:, readable].mean(1))}
        for lab in labs:
            out["seeds"][lab] = {"all": score251.seed_m(r2, lab, readable), "heldout": score251.seed_m(r2h, lab, readable)}
    for x, y in CELLS:
        if x in per and y in per:
            blk = {}
            for i, key in enumerate(("all", "heldout")):
                d, ds = per[x][i][0] - per[y][i][0], per[x][i][1] - per[y][i][1]
                blk[key] = score251.summary(d[readable].mean(), ds[:, readable].mean(1))
            out["diffs"][f"{x}-{y}"] = blk
    return out


def anatomy(codes, sides, a):
    import adni_anchors as A
    import code_to_code as T
    import own_parts as O
    import retrain as RT
    import shared_measures as SM
    import width as W

    reps, ids = A.representations(codes, {}, [], a.bank2)
    values, near, _ = A.load_anchors(a.anchors, manifest=a.manifest)
    main = {s for s in values if s in near}
    raw, cols, _ = SM.raw_measures(a.anchors, a.freesurfer)
    names, rows_tr, rows_he, x_tr, x_he, _, _ = O.table(raw, cols, ids[0], ids[1], main)
    n_tr, n = len(rows_tr), len(rows_tr) + len(rows_he)
    folds, idx, idx_he = T.fold_list(n), A.boot_indices(n, seed=181), A.boot_indices(n - n_tr, seed=181)
    out = {"subjects": {"train": n_tr, "heldout": n - n_tr}, "measures": len(names)}
    for k in (0, W.RULE_K):
        y_tr, y_he, _, _ = O.own(x_tr, x_he, k)
        y = np.vstack([y_tr, y_he])
        r2, boot, r2h, booth = RT.read(reps, rows_tr, rows_he, y, folds, idx, idx_he)
        readable = np.maximum(r2["image"]["T1"]["kernel"], r2["image"]["FLAIR"]["kernel"]) >= W.READABLE
        key = "whole" if k == 0 else "own"
        out[key] = arm_stats(r2, boot, r2h, booth, readable, sides)
        print(f"anatomy {key}: {out[key]['readable']} readable; M held out "
              f"{json.dumps({x: round(m['heldout']['point'], 4) for x, m in out[key]['M'].items()})}", flush=True)
    return out


def side_paths(root, stops):
    """label -> export path for every side and seed (stopped sides at their stopping points)."""
    root = Path(root)
    out = {}
    for s in SEEDS:
        out[f"Rstop_s{s}"] = root / RSTOP.format(seed=s, k=R_STOPS[s] // 1000)
        for side, arm in STOPPED.items():
            step = stops[arm].get(str(s))
            if step:
                out[f"{side}_s{s}"] = root / STOP_EXPORT.format(run=run_of(arm, s), k=step // 1000)
        for side, rel in FIXED.items():
            out[f"{side}_s{s}"] = root / rel.format(s)
    return out


def score(out, a):
    import seeds260

    root = Path(a.adni)
    stops = json.loads((Path(out).parent / "stops.json").read_text())
    paths = side_paths(root, stops["stops"])
    ref_ids = all_ids(root / FIXED["R"].format(42))
    result = {"stops": stops, "exports": {}, "groups": {}}
    for label, p in sorted(paths.items()):
        side = side_of(label)
        if side in STOPPED and p.exists():
            result["exports"][label] = export_check(p, stops["stops"][STOPPED[side]][str(seed_of(label))], ref_ids)
        elif side == "Rstop" and p.exists():
            result["exports"][label] = export_check(p, R_STOPS[seed_of(label)], ref_ids)
    print("exports", json.dumps({k: v["ok"] for k, v in result["exports"].items()}), flush=True)
    xp = root / X_EXPORT
    result["gate_x"] = gate_x(xp, root / FIXED["R1"].format(X_SEED)) if xp.exists() else {"passes": False,
                                                                                            "missing": True}
    print("gate X", json.dumps(result["gate_x"]), flush=True)
    Path(out).write_text(json.dumps(result, indent=1))
    for group, sides in GROUPS.items():
        found = {k: p for k, p in paths.items() if side_of(k) in sides}
        present = {k: p for k, p in found.items() if p.exists()
                   and (side_of(k) in FIXED or result["exports"].get(k, {}).get("ok"))}
        missing = sorted(k for k in found if k not in present)
        g = {"loaded": [], "missing": missing}
        result["groups"][group] = g
        if not present:
            continue
        codes, _, (n_train, n_new) = seeds260.load(present)
        g.update(loaded=sorted(codes), subjects={"train": n_train, "new": n_new},
                 units={k: int(v[0].shape[2]) for k, v in codes.items()})
        print(f"{group}: loaded {sorted(codes)}; missing {missing}; {n_train} training and {n_new} new people", flush=True)
        g["memorisation"] = memorised(codes, sides, n_train)
        Path(out).write_text(json.dumps(result, indent=1))
        g["agreement"] = agreement(codes, sides, n_train)
        Path(out).write_text(json.dumps(result, indent=1))
        g["anatomy"] = anatomy({k: str(present[k]) for k in present}, sides, a)
        Path(out).write_text(json.dumps(result, indent=1))
    Path(out).write_text(json.dumps(result, indent=1))
    print(f"SCORE {out}", flush=True)


# --- the rules (PC) --------------------------------------------------------------------------------------------------


def word_b(delta):
    if delta >= MARGIN_B:
        return "less memorisation"
    if delta <= -MARGIN_B:
        return "more memorisation"
    return "no difference"


def median_drop(rows):
    return float(np.median([r["own"]["drop"] for r in rows.values()]))


def reading_word(arm):
    if not arm.get("read"):
        return "not read"
    if arm["rule_m"] == "not memorised":
        return "the AMIGO people stop it, with early stopping"
    if arm["rule_b"] == "less memorisation":
        return "they reduce it, not enough"
    return "no help with early stopping"


def rules(score_path, summary_path=None, json_path=None):
    import memorisation as M

    sc = json.loads(Path(score_path).read_text())
    groups = sc["groups"]
    loaded = [k for g in groups.values() for k in g.get("loaded", [])]
    mem = {side: rows for g in groups.values() for side, rows in g.get("memorisation", {}).items()}
    stops, checks = sc["stops"]["stops"], sc["stops"]["checks"]
    s_ok = {f"{arm}_s{s}": bool(checks.get(f"{arm}_s{s}", {}).get("complete")
                                and checks.get(f"{arm}_s{s}", {}).get("log_agrees")) for arm in LAST for s in SEEDS}
    s_r = bool(sc["stops"].get("r_stops_reproduced")) and all(s_ok[f"R_s{s}"] for s in SEEDS)
    x_ok = bool(sc.get("gate_x", {}).get("passes"))
    got = {side: {s: mem.get(side, {}).get(str(s), {}).get("own", {}).get("drop") for s in SEEDS} for side in GATE_G}
    g_ok = all(v is not None and abs(v - GATE_G[side][s]) <= TOL for side in GATE_G for s, v in got[side].items())

    def ok(side, s):
        label = f"{side}_s{s}"
        if label not in loaded:
            return False
        if side in STOPPED:
            return s_ok[f"{STOPPED[side]}_s{s}"] and sc["exports"].get(label, {}).get("ok", False)
        if side == "Rstop":
            return s_r and sc["exports"].get(label, {}).get("ok", False)
        return True

    sides = [*REF_OF.values(), *REF_OF, *FIXED]
    kept = {side: [s for s in SEEDS if ok(side, s)] for side in dict.fromkeys(sides)}
    t_ok = {side: len(v) >= MIN_SEEDS for side, v in kept.items()}
    out = {"gates": {"S": {"runs": s_ok, "R_stops": s_r}, "X": sc.get("gate_x"), "G": g_ok, "G_values": got,
                     "T": t_ok, "kept": kept}, "stops": stops, "arms": {}, "readings": {}, "described": {}}
    fmt = lambda v: f"{v:.4f}" if v is not None else "-"  # noqa: E731
    lines = [f"Stage 290 rules (score {Path(score_path).name}): gate G {'passes' if g_ok else 'FAILS'} (R_stop's drops "
             + ", ".join(f"s{s} {fmt(v)}" for s, v in got["Rstop"].items()) + "; R1's "
             + ", ".join(f"s{s} {fmt(v)}" for s, v in got["R1"].items()) + f"); gate X {'passes' if x_ok else 'FAILS'} "
             f"(largest difference {sc.get('gate_x', {}).get('ratio', float('nan')):.2e} of the code's SD); gate S: "
             f"stage 272's R stops {'reproduced' if s_r else 'NOT reproduced'}"]
    for arm in ("A2", "R1", "A1"):
        lines.append(f"  stopping points {arm}: " + ", ".join(f"s{s} {stops[arm].get(str(s))}"
                                                              f"{'' if s_ok[f'{arm}_s{s}'] else ' (gate S fails)'}"
                                                              for s in SEEDS))
    for side in kept:
        lines.append(f"  {side}: seeds kept {kept[side]} (gate T {'passes' if t_ok[side] else 'fails'})")

    def read(side, ref):
        rows = {str(s): mem[side][str(s)] for s in kept[side]}
        ref_rows = {str(s): mem[ref][str(s)] for s in kept[ref]}
        arm_drop, ref_drop = median_drop(rows), median_drop(ref_rows)
        delta = ref_drop - arm_drop
        return {"read": True, "reference": ref, "rule_m": M.verdict_m(rows, D_STAR), "arm_drop": arm_drop,
                "ref_drop": ref_drop, "delta_b": delta, "rule_b": word_b(delta),
                "ref_rule_m": M.verdict_m(ref_rows, D_STAR),
                "drops": {s: r["own"]["drop"] for s, r in rows.items()},
                "shares": {s: r["memorised_share"] for s, r in rows.items()}}

    def line(side, r, what):
        return (f"{side} {what} {r['reference']}: rule M {r['rule_m']} (drops "
                + " / ".join(f"{v:.3f}" for v in r["drops"].values()) + ", shares "
                + " / ".join(f"{v:.2f}" for v in r["shares"].values())
                + f"); rule B {r['rule_b']} (median {r['arm_drop']:.3f} against {r['ref_drop']:.3f}, "
                f"Delta_B {r['delta_b']:+.3f}); {r['reference']} rule M {r['ref_rule_m']}")

    for side, ref in REF_OF.items():
        if not (g_ok and x_ok and t_ok[side] and t_ok[ref] and side in mem and ref in mem):
            out["arms"][side] = {"read": False}
            lines.append(f"{side} against {ref}: not read (gates)")
            continue
        out["arms"][side] = read(side, ref)
        lines.append(line(side, out["arms"][side], "against"))
    for res, (side, ref) in RESOLUTION.items():
        word = reading_word(out["arms"].get(side, {}))
        out["readings"][res] = word
        lines.append(f"READING {res}: {word} (stops: {side} "
                     + "/".join(str(stops[STOPPED[side]].get(str(s))) for s in SEEDS) + f", {ref} "
                     + "/".join(str(R_STOPS[s] if ref == "Rstop" else stops['R1'].get(str(s))) for s in SEEDS)
                     + "; R and R1 trained 20,000 steps, A2 and A1 48,000)")
    for side, ref in EARLY:
        if g_ok and t_ok[side] and t_ok[ref] and side in mem and ref in mem:
            r = read(side, ref)
            out["described"][f"{side}-{ref}"] = r
            lines.append("described, early stopping: " + line(side, r, "against"))
    if all(s in mem and t_ok[s] for s in ("R1stop", "Rstop")):
        drops = {s: median_drop({str(k): mem[s][str(k)] for k in kept[s]}) for s in ("Rstop", "R1stop")}
        out["described"]["2mm vs 1mm, stopped"] = drops
        lines.append("described, resolution: median drops " + ", ".join(f"{s} {d:.3f}" for s, d in drops.items()))
    for g, block in groups.items():
        for key, cell in block.get("agreement", {}).get("cells", {}).items():
            lines.append(f"described, agreement {key}: D {cell['D']['point']:+.3f} [{cell['D']['lo']:+.3f},"
                         f" {cell['D']['hi']:+.3f}]")
        an = block.get("anatomy", {})
        for tb in TABLES:
            for side, m in an.get(tb, {}).get("M", {}).items():
                lines.append(f"described, anatomy {tb} {side}: held-out M {m['heldout']['point']:.3f}")
            for key, d in an.get(tb, {}).get("diffs", {}).items():
                h = d["heldout"]
                lines.append(f"described, anatomy {tb} {key}: held-out M difference {h['point']:+.3f} "
                             f"[{h['lo']:+.3f}, {h['hi']:+.3f}]")
    text = "\n".join(lines)
    print(text)
    if summary_path:
        Path(summary_path).write_text(text + "\n")
    if json_path:
        Path(json_path).write_text(json.dumps(out, indent=1))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("curves")
    c.add_argument("adni")
    c.add_argument("out")
    t = sub.add_parser("stop")
    t.add_argument("out")
    t.add_argument("arm", choices=("A2", "R1", "A1"))
    t.add_argument("seed", type=int, choices=SEEDS)
    s = sub.add_parser("score")
    s.add_argument("out")
    for flag in ("--adni", "--bank2", "--anchors", "--freesurfer", "--manifest"):
        s.add_argument(flag, required=True)
    r = sub.add_parser("rules")
    r.add_argument("score")
    r.add_argument("--summary")
    r.add_argument("--json")
    a = p.parse_args()
    if a.cmd == "curves":
        curves(a.adni, a.out)
    elif a.cmd == "stop":
        result = json.loads((Path(a.out) / "stops.json").read_text())
        step = result["stops"][a.arm][str(a.seed)]
        if not (result["checks"][f"{a.arm}_s{a.seed}"]["complete"] and step):
            raise SystemExit(f"{a.arm} seed {a.seed}: no complete curve")
        print(step)
    elif a.cmd == "score":
        score(a.out, a)
    else:
        rules(a.score, a.summary, a.json)


if __name__ == "__main__":
    main()

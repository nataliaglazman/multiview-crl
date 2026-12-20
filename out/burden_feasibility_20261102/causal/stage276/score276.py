"""Stage 276 (rules in causal/stage276/NOTES.md, written 20 Dec before this code or any run): does training scan-only E512
on the AMIGO people as well stop it memorising, at 2 mm (A2 against stage 267's R) and at 1 mm (A1 against R1, both
with the fifth convolution)? A2 and A1 are read at 20,000 steps (equal steps) and 48,000 (equal passes per person).

  python score276.py score OUT --adni DIR --bank2 DIR --anchors CSV --freesurfer CSV --manifest CSV   # cluster, CPU
  python score276.py rules SCORE --finals TXT [--summary TXT] [--json JSON]                           # PC

The measures are stage 267's, unchanged: memorisation (stage 188's measure through stage 222's memorisation.py on each
512-unit code's top 20 components, seeds260.reduced_codes), seed agreement (stage 184's top-20 a through stage 222's
seed_stability.py, described) and anatomy (stage 187's readout through stage 251's calls, held-out M, described). The 2 mm
and 1 mm codes are loaded and scored as two groups; the image reference for the anatomy's readable measures is the 2 mm
bank in both (the 1 mm bank holds the same people in the same order, checked 20 Dec by the ID files' checksums).

Run with PYTHONPATH=<stage260>:<stage222>:<stage251>:<stage187>[:<stage90>]:<stage root>:<stage276>:<shim>:.
Everything written is an aggregate over people.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

SEEDS = (42, 1, 2)
VIEWS = ("T1", "FLAIR")
R_RUN = "adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_s{}"
RUN = {"A2": "adni_n4_96_codebatch_predict0_c512_48k_j3_aeenc_scanonly_amigo_s{}",
       "R1": "adni_n4_192_codebatch_predict0_c512_20k_j3_aeenc5_scanonly_s{}",
       "A1": "adni_n4_192_codebatch_predict0_c512_48k_j3_aeenc5_scanonly_amigo_s{}"}
CODES = {  # side -> export, relative to the cluster checkout's adni/ folder
    "R": f"stage267/exports/{R_RUN}.npz",
    "A2_20k": f"stage276/exports/{RUN['A2'].replace('_s{}', '_s{}_step20k')}.npz",
    "A2_48k": f"stage276/exports/{RUN['A2'].replace('_s{}', '_s{}_step48k')}.npz",
    "R1": f"stage276/exports/{RUN['R1'].replace('_s{}', '_s{}_step20k')}.npz",
    "A1_20k": f"stage276/exports/{RUN['A1'].replace('_s{}', '_s{}_step20k')}.npz",
    "A1_48k": f"stage276/exports/{RUN['A1'].replace('_s{}', '_s{}_step48k')}.npz",
}
GROUPS = {"2mm": ("R", "A2_20k", "A2_48k"), "1mm": ("R1", "A1_20k", "A1_48k")}
ARM_OF = {"R": "R", "A2_20k": "A2", "A2_48k": "A2", "R1": "R1", "A1_20k": "A1", "A1_48k": "A1"}
STEP_OF = {"R": 20000, "A2_20k": 20000, "A2_48k": 48000, "R1": 20000, "A1_20k": 20000, "A1_48k": 48000}
REF_OF = {"A2_20k": "R", "A2_48k": "R", "A1_20k": "R1", "A1_48k": "R1"}
RESOLUTION = {"2mm": ("A2", "R"), "1mm": ("A1", "R1")}
CELLS = (("A2_20k", "R"), ("A2_48k", "R"), ("A2_48k", "A2_20k"), ("A1_20k", "R1"), ("A1_48k", "R1"),
         ("A1_48k", "A1_20k"))  # described: D = a(first) - a(second); anatomy differences the same
TABLES = ("whole", "own")
REDUCED = 20
D_STAR = 0.027  # stage 188's family-wise null drop
MARGIN_B = 0.08  # stage 188's simulation, as stages 266 and 267 used it
TOL = 0.002
GATE_RM = {42: 0.27378776918428555, 1: 0.3099925881469901, 2: 0.3046953590142622}  # stage 267's R, score.json
MIN_SEEDS = 2
GATE_L = 0.5
FIRST = 50
EQUAL_PASSES = 48000


def seed_of(label):
    return int(label.rsplit("_s", 1)[1])


def side_of(label):
    return label.rsplit("_s", 1)[0]


def labels_of(labels, side):
    return [k for k in labels if side_of(k) == side]


def run_name(side, seed):
    return (R_RUN if side == "R" else RUN[ARM_OF[side]]).format(seed)


# --- memorisation, agreement and anatomy (cluster) -------------------------------------------------------------------


def memorised(codes, sides, n_train):
    """Stage 188's measure per side on its top 20 components, each seed's own part against its own side's other seeds
    (stage 267's memorised(), with this stage's sides)."""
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
    """Each seed of a side predicts the other seeds' top 20 of its side (stage 267's agreement, this group's cells)."""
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
    """M per side (the seeds' median of the view-averaged R2), all people and held out; each seed's M; the
    differences, paired over the shared resamples (stage 267's arm_stats with this stage's sides)."""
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
    """Stage 187's readout: stage 267's anatomy(), the same calls in the same order, with this group's sides."""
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


def score(out, a):
    import seeds260

    root = Path(a.adni)
    result = {"groups": {}}
    ids = {}
    for group, sides in GROUPS.items():
        found = {f"{side}_s{s}": root / CODES[side].format(s) for side in sides for s in SEEDS}
        present = {k: p for k, p in found.items() if p.exists()}
        missing = sorted(k for k in found if k not in present)
        g = {"loaded": [], "missing": missing}
        result["groups"][group] = g
        if not present:
            continue
        codes, _, (n_train, n_new) = seeds260.load(present)
        first = present[sorted(present)[0]]
        with np.load(first) as d:
            n_val = int(d["code_val"].shape[1])
            ids[group] = (d["ids_train"].astype(str), np.concatenate([d["ids_val"], d["ids_test"]]).astype(str))
        g.update(loaded=sorted(codes), subjects={"train": n_train, "new": n_new, "val": n_val},
                 units={k: int(v[0].shape[2]) for k, v in codes.items()})
        print(f"{group}: loaded {sorted(codes)}; missing {missing}; {n_train} training and {n_new} new people", flush=True)
        g["memorisation"] = memorised(codes, sides, n_train)
        Path(out).write_text(json.dumps(result, indent=1))
        g["agreement"] = agreement(codes, sides, n_train)
        Path(out).write_text(json.dumps(result, indent=1))
        g["anatomy"] = anatomy({k: str(present[k]) for k in present}, sides, a)
        Path(out).write_text(json.dumps(result, indent=1))
    if len(ids) == 2:
        result["same_people"] = bool(all(np.array_equal(x, y) for x, y in zip(ids["2mm"], ids["1mm"])))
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


def finals_lines(text):
    """finals.txt ("RUN: line") -> {run: {"lines": [...]}} plus stage 251's parse of the step lines."""
    import score251

    out = score251.finals_of(text)
    for line in text.splitlines():
        if ": " in line:
            run, rest = line.split(": ", 1)
            out.setdefault(run, {}).setdefault("lines", []).append(rest)
    return out


def gate_l(finals, loaded):
    """Per side and seed loaded: the training InfoNCE's 50-step average at the read step at most half its step-50
    value; the GPU; resumes counted from the log."""
    out = {}
    for side, step in STEP_OF.items():
        for s in SEEDS:
            if f"{side}_s{s}" not in loaded:
                continue
            rec = finals.get(run_name(side, s), {})
            first = rec.get(FIRST, {}).get("train", {}).get("global")
            last = rec.get(step, {}).get("train", {}).get("global")
            resumes = sum(line.startswith("resumed after step") for line in rec.get("lines", []))
            out[f"{side}_s{s}"] = {"first": first, "last": last, "gpu": rec.get("gpu"), "resumes": resumes,
                                   "passes": first is not None and last is not None and last <= GATE_L * first}
    return out


def gate_e(finals, recorded):
    """Each A seed's log names the recorded extra bank digest and kept list (recorded: {"A2": (digest, keep_sha),
    "A1": ...})."""
    out = {}
    for arm in ("A2", "A1"):
        for s in SEEDS:
            rec = finals.get(RUN[arm].format(s))
            if rec is None:
                continue
            digest, keep = recorded.get(arm, (None, None))
            want = f"(sha256 {digest}); kept "
            out[f"{arm}_s{s}"] = any(line.startswith("extra bank: ") and want in line and f"(sha256 {keep});" in line
                                     and "; training set 1121 + " in line for line in rec.get("lines", []))
    return out


def rules(score_path, finals_path, summary_path=None, json_path=None, recorded=None):
    import memorisation as M

    sc = json.loads(Path(score_path).read_text())
    finals = finals_lines(Path(finals_path).read_text())
    groups = sc["groups"]
    loaded = [k for g in groups.values() for k in g.get("loaded", [])]
    mem = {side: rows for g in groups.values() for side, rows in g.get("memorisation", {}).items()}
    gl = gate_l(finals, loaded)
    ge = gate_e(finals, recorded or {})
    kept = {side: [s for s in SEEDS if f"{side}_s{s}" in loaded and gl.get(f"{side}_s{s}", {}).get("passes")
                   and (ARM_OF[side] not in ("A2", "A1") or ge.get(f"{ARM_OF[side]}_s{s}", False))]
            for side in STEP_OF}
    got_rm = {s: mem.get("R", {}).get(str(s), {}).get("own", {}).get("drop") for s in GATE_RM}
    g_ok = all(v is not None and abs(v - GATE_RM[s]) <= TOL for s, v in got_rm.items())
    t_ok = {side: len(kept[side]) >= MIN_SEEDS for side in STEP_OF}
    out = {"gates": {"G": g_ok, "G_values": got_rm, "T": t_ok, "kept": kept, "L": gl, "E": ge,
                     "same_people": sc.get("same_people")}, "arms": {}, "readings": {}, "described": {}}
    lines = [f"Stage 276 rules (score {Path(score_path).name}): gate G {'passes' if g_ok else 'FAILS'} (R's drops "
             + ", ".join(f"s{s} {v:.4f}" if v is not None else f"s{s} -" for s, v in got_rm.items()) + ")"]
    for side in STEP_OF:
        lines.append(f"  {side}: seeds kept {kept[side]} (gate T {'passes' if t_ok[side] else 'fails'}); "
                     + "; ".join(f"s{s} InfoNCE {r['first']}->{r['last']} resumes {r['resumes']} {r['gpu']}"
                                 for k, r in gl.items() if side_of(k) == side for s in [seed_of(k)]))
    for side, ref in REF_OF.items():
        if not (g_ok and t_ok[side] and t_ok[ref]):
            out["arms"][side] = {"read": False}
            lines.append(f"{side} against {ref}: not read (gates)")
            continue
        rows = {str(s): mem[side][str(s)] for s in kept[side]}
        ref_rows = {str(s): mem[ref][str(s)] for s in kept[ref]}
        m_word = M.verdict_m(rows, D_STAR)
        arm_drop, ref_drop = median_drop(rows), median_drop(ref_rows)
        delta = ref_drop - arm_drop
        out["arms"][side] = {"read": True, "reference": ref, "rule_m": m_word, "arm_drop": arm_drop,
                             "ref_drop": ref_drop, "delta_b": delta, "rule_b": word_b(delta),
                             "drops": {s: r["own"]["drop"] for s, r in rows.items()},
                             "shares": {s: r["memorised_share"] for s, r in rows.items()}}
        lines.append(f"{side} ({STEP_OF[side]:,} steps) against {ref}: rule M {m_word} (drops "
                     + " / ".join(f"{r['own']['drop']:.3f}" for r in rows.values()) + ", shares "
                     + " / ".join(f"{r['memorised_share']:.2f}" for r in rows.values())
                     + f"); rule B {word_b(delta)} (median {arm_drop:.3f} against {ref_drop:.3f}, Delta_B {delta:+.3f})")
    for res, (arm, ref) in RESOLUTION.items():
        main, steps = out["arms"].get(f"{arm}_48k", {}), out["arms"].get(f"{arm}_20k", {})
        if not main.get("read"):
            word = "not read"
        elif main["rule_m"] == "not memorised":
            word = "the AMIGO people stop it"
        elif main["rule_b"] == "less memorisation":
            word = "they reduce it, not enough"
        else:
            word = "no help at equal passes"
        at20 = None
        if steps.get("read"):
            at20 = ("the AMIGO people stop it" if steps["rule_m"] == "not memorised" else
                    "they reduce it, not enough" if steps["rule_b"] == "less memorisation" else "no help")
        out["readings"][res] = {"equal_passes": word, "equal_steps": at20}
        lines.append(f"READING {res}: {word} (at equal passes, 48,000 steps); at equal steps (20,000): {at20}")
    for res, sides in (("2mm vs 1mm", ("R", "R1")), ("2mm vs 1mm at 48k", ("A2_48k", "A1_48k"))):
        if all(s in mem and len(kept[s]) >= MIN_SEEDS for s in sides):
            drops = {s: median_drop({str(k): mem[s][str(k)] for k in kept[s]}) for s in sides}
            out["described"][res] = drops
            lines.append(f"described, {res}: median drops " + ", ".join(f"{s} {d:.3f}" for s, d in drops.items()))
    for g, block in groups.items():
        cells = block.get("agreement", {}).get("cells", {})
        for key, cell in cells.items():
            lines.append(f"described, agreement {key}: D {cell['D']['point']:+.3f} [{cell['D']['lo']:+.3f},"
                         f" {cell['D']['hi']:+.3f}]")
        an = block.get("anatomy", {})
        for tb in TABLES:
            for side, m in an.get(tb, {}).get("M", {}).items():
                lines.append(f"described, anatomy {tb} {side}: held-out M {m['heldout']['point']:.3f}")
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
    s = sub.add_parser("score")
    s.add_argument("out")
    for flag in ("--adni", "--bank2", "--anchors", "--freesurfer", "--manifest"):
        s.add_argument(flag, required=True)
    r = sub.add_parser("rules")
    r.add_argument("score")
    r.add_argument("--finals", required=True)
    r.add_argument("--summary")
    r.add_argument("--json")
    r.add_argument("--recorded", help="JSON {arm: [extra digest, kept list sha256]} (gate E)")
    a = p.parse_args()
    if a.cmd == "score":
        score(a.out, a)
    else:
        recorded = json.loads(Path(a.recorded).read_text()) if a.recorded else {}
        rules(a.score, a.finals, a.summary, a.json, recorded)


if __name__ == "__main__":
    main()

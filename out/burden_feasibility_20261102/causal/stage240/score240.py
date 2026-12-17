"""Stage 240 (rules in causal/stage240/NOTES.md, written 16 Dec 2026 before this code or any result; correction 1 at
17:45, margins and checks recorded at 21:30, before this file): do the 2 mm 20-unit contrastive seeds' seed-specific
directions carry anatomy? Stage 188's split of each seed of C (stage 131's three seeds) into the part the other seeds
reproduce (S) and its own part (O), the seeds joined (J, J20), stage 187's FreeSurfer readout of each (core240.anatomy),
the gates and the rules. CV (stage 220's V100 seeds) is the replica; stage 150's 64-unit codes are G1's second code
and a described contrast.

  python score240.py score OUT --adni DIR --bank2 DIR --anchors CSV --freesurfer CSV --manifest CSV    # cluster, CPU
  python score240.py rules SCORE [--summary TXT]                                                      # PC or cluster

Run with PYTHONPATH=<stage240>:<stage187>:out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
Everything written is an aggregate over subjects.
"""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

import batches as B
import core240 as C
import memorisation as MEM

SEEDS = (42, 1, 2)
P1 = "adni_n4_96_codebatch_predict1"
RUNS = {"C": f"stage131/exports/{P1}_c20_20k_j3_s{{}}.npz",  # stage 131
        "CV": f"stage220/exports/{P1}_c20_20k_j3_v100_s{{}}.npz",  # stage 220: the same recipe on V100s
        "c64": f"stage150/c64/exports/{P1}_c64_20k_j3_s{{}}.npz"}  # stage 150's 64-unit codes
SPLIT = ("C", "CV")  # the codes split into S and O
NEEDED = ("C", "c64")  # gate G1 reads both
# The margins: noise240.py's 200 N0 draws (sim/margins.json, the held-out subjects); every 95th percentile was below
# the .01 floor (NOTES, "Margins and checks"). A test checks these against the file.
MARGINS = {"whole": {"m_K": 0.01, "m_J": 0.01, "m_J20": 0.01}, "own": {"m_K": 0.01, "m_J": 0.01, "m_J20": 0.01}}
# Rule J read with J20 (where gate S_J fails): the share of draws reading "adds" under N1 at q = 6 and "adds nothing"
# under N0 (NOTES, the caveat; a test recomputes them from sim/).
J20_POWER = {"whole": 0.125, "own": 0.63}
J20_NULL = {"whole": 1.0, "own": 0.985}
GATE_G1 = 0.002
REF_G1 = {  # stage 205's C and stage 187's 64-unit codes: M on all and on the held-out subjects
    "C": {"whole": {"all": 0.185105, "heldout": 0.186154}, "own": {"all": 0.105498, "heldout": 0.093520}},
    "c64": {"whole": {"all": 0.212581, "heldout": 0.200072}, "own": {"all": 0.165860, "heldout": 0.132158}}}
GATE_G2 = 0.005
REF_G2 = {42: 0.489357, 1: 0.444611, 2: 0.460270}  # stage 188's own-part drops (contrastive_2mm)
HELDOUT_ONLY = ("", "S", "J")  # the readout fitted on the held-out subjects alone: W, S and J (described)


def paths(root):
    return {f"{g}_s{s}": Path(root) / run.format(s) for g, run in RUNS.items() for s in SEEDS}


def seed_labels(group, part=""):
    return [f"{group}_{part}_s{s}" if part else f"{group}_s{s}" for s in SEEDS]


def plan(present):
    """The groups (name -> representation labels) and contrasts (name -> (minuend, subtrahend)) for the codes present.
    C's contrasts carry the rules' names (K, J, J20); CV's are prefixed."""
    groups, contrasts = {}, {}
    for g in SPLIT:
        if g not in present:
            continue
        pre = "" if g == "C" else f"{g}_"
        groups.update({g: seed_labels(g), f"{g}_S": seed_labels(g, "S"), f"{g}_O": seed_labels(g, "O"),
                       f"{g}_J": [f"{g}_J"], f"{g}_J20": [f"{g}_J20"]})
        contrasts.update({f"{pre}K": (f"{g}_S", g), f"{pre}J": (f"{g}_J", g), f"{pre}J20": (f"{g}_J20", g),
                          f"{pre}J_vs_J20": (f"{g}_J", f"{g}_J20"), f"{pre}O_vs_noise": (f"{g}_O", "noise")})
        if "c64" in present:
            contrasts[f"{pre}J_vs_c64"] = (f"{g}_J", "c64")
    if "c64" in present:
        groups["c64"] = seed_labels("c64")
    groups.update({"noise": ["noise"], "image": ["image"]})
    return groups, contrasts


def split_stats(parts, info):
    """memorisation.measure's numbers from core240.split's parts (the same decomposition, not run twice): per seed, each
    part's cross-view agreement among training and new subjects, its drop, the memorised share, the cross-seed share."""
    out = {}
    for s in parts:
        row = {"cross_seed": [float(x) for x in info[s]["cross_seed"]],
               "hyper": [{k: float(v) for k, v in h.items()} for h in info[s]["hyper"]]}
        for name in MEM.PARTS:
            a_tr, a_new = MEM.cross_view(*parts[s][name])
            row[name] = {"train": a_tr, "new": a_new, "drop": a_tr - a_new}
        own = row["own"]
        row["memorised_share"] = (1 - max(own["new"], 0.0) / own["train"]) if own["train"] > 0.05 else float("nan")
        out[str(s)] = row
    return out


def gate_g1(anatomy):
    gaps = {f"{g} {t} {k}": abs(anatomy[t]["M"][g][k]["point"] - v)
            for g, ref in REF_G1.items() if g in anatomy["whole"]["M"] for t, sets in ref.items()
            for k, v in sets.items()}
    ok = len(gaps) == 8 and max(gaps.values()) <= GATE_G1
    return ok, gaps


def gate_g2(split_c):
    gaps = {str(s): abs(split_c[str(s)]["own"]["drop"] - REF_G2[s]) for s in SEEDS if str(s) in split_c}
    ok = len(gaps) == len(SEEDS) and max(gaps.values()) <= GATE_G2
    return ok, gaps


def readable_masks(reps, rows_tr, rows_he, x_tr, x_he):
    """The readable measures per table, as core240.anatomy computes them (the image's kernel R2 over all subjects at
    .10 or more in either view), for the held-out-only readout."""
    import adni_anchors as A
    import code_to_code as T
    import own_parts as O
    import width as W

    n = len(rows_tr) + len(rows_he)
    tables = [np.vstack(O.own(x_tr, x_he, k)[:2]) for _, k in C.TABLES]
    counts = {"all": C.counts_of(A.boot_indices(n, seed=C.SEED), n)}
    r2, _ = C.read({"image": reps["image"]}, rows_tr, rows_he, np.hstack(tables), T.fold_list(n), counts, ("all",))
    edges = np.cumsum([0] + [y.shape[1] for y in tables])
    img = r2["all"]["image"]
    best = np.maximum(img["T1"]["kernel"], img["FLAIR"]["kernel"])
    return {key: best[lo:hi] >= W.READABLE for (key, _), lo, hi in zip(C.TABLES, edges[:-1], edges[1:])}


def heldout_only(reps, rows_he, x_tr, x_he, readable, log=print):
    """The readout fitted on the held-out subjects alone (five folds within them, code_to_code.fold_list), for C's W,
    S and J, over the main analysis's readable measures (described). The own parts are the main analysis's (fitted on
    the training rows)."""
    import adni_anchors as A
    import code_to_code as T
    import own_parts as O

    m = len(rows_he)
    groups = {"C": seed_labels("C"), "C_S": seed_labels("C", "S"), "C_J": ["C_J"]}
    contrasts = {"K": ("C_S", "C"), "J": ("C_J", "C")}
    sub = {lab: reps[lab] for labs in groups.values() for lab in labs}
    tables = [O.own(x_tr, x_he, k)[1] for _, k in C.TABLES]
    counts = {"all": C.counts_of(A.boot_indices(m, seed=C.SEED), m)}
    r2_all, boot_all = C.read(sub, np.array([], dtype=int), rows_he, np.hstack(tables), T.fold_list(m), counts, ("all",))
    edges = np.cumsum([0] + [y.shape[1] for y in tables])
    out = {"subjects": m}
    for (key, _), lo, hi in zip(C.TABLES, edges[:-1], edges[1:]):
        r2 = {"all": {lab: {v: {"kernel": r["kernel"][lo:hi]} for v, r in per.items()}
                      for lab, per in r2_all["all"].items()}}
        boot = {"all": {lv: b[:, lo:hi] for lv, b in boot_all["all"].items()}}
        stats, _ = C.statistics(r2, boot, readable[key], groups, contrasts)
        out[key] = {"readable": stats["readable"], "M": {g: v["all"] for g, v in stats["M"].items()},
                    "delta": {c: v["all"] for c, v in stats["delta"].items()}}
        log(f"held-out only {key}: M " + ", ".join(f"{g} {v['point']:.4f}" for g, v in out[key]["M"].items())
            + "; " + ", ".join(f"Δ_{c} {v['point']:+.4f}" for c, v in out[key]["delta"].items()))
    return out


def analyse(codes, n_train, reps, rows_tr, rows_he, x_tr, x_he, names, save=lambda r: None, log=print):
    """Everything after loading. codes: label -> (training (2, n, d), new (2, m, d)) for the exports; reps:
    adni_anchors.representations' (the same exports and "image"), to which this adds S, O, J, J20 and noise."""
    result = {"split": {}, "gates": {}}
    labels = MEM.fold_labels(n_train)
    present = {g for g in RUNS if all(f"{g}_s{s}" in codes for s in SEEDS)}
    for g in SPLIT:
        if g not in present:
            continue
        t = time.time()
        parts, info = C.split({s: codes[f"{g}_s{s}"] for s in SEEDS}, labels)
        result["split"][g] = split_stats(parts, info)
        for s, row in result["split"][g].items():
            log(MEM.seed_line(f"split {g} seed {s}", row))
        log(f"split {g}: {time.time() - t:.0f} s")
        reps.update(C.derived(parts, prefix=f"{g}_"))
    if "C" in present:
        ok, gaps = gate_g2(result["split"]["C"])
        result["gates"]["G2"] = {"pass": ok, "gaps": gaps}
        log(f"gate G2 (C's own-part drops against stage 188's, within {GATE_G2}): {'pass' if ok else 'FAIL'}; "
            f"gaps {json.dumps({k: round(v, 6) for k, v in gaps.items()})}")
    save(result)
    n_new = next(iter(codes.values()))[1].shape[1]
    reps["noise"] = C.noise_rep(n_train, n_new)
    groups, contrasts = plan(present)
    t = time.time()
    result["anatomy"] = C.anatomy(reps, rows_tr, rows_he, x_tr, x_he, groups, contrasts, names=names, log=log)
    result["anatomy"]["seconds"] = round(time.time() - t)
    ok, gaps = gate_g1(result["anatomy"])
    result["gates"]["G1"] = {"pass": ok, "gaps": gaps}
    log(f"gate G1 (C's and the 64-unit codes' M against stages 205 and 187, within {GATE_G1}): "
        f"{'pass' if ok else 'FAIL'}; largest gap {max(gaps.values(), default=float('nan')):.6f}")
    save(result)
    if "C" in present:
        readable = readable_masks(reps, rows_tr, rows_he, x_tr, x_he)
        for key, mask in readable.items():
            if int(mask.sum()) != result["anatomy"][key]["readable"]:
                raise SystemExit(f"{key}: {int(mask.sum())} readable measures here, "
                                 f"{result['anatomy'][key]['readable']} in the main analysis")
        result["heldout_only"] = heldout_only(reps, rows_he, x_tr, x_he, readable, log=log)
    return result


def study_modules():
    """Every loaded module from the study's folders (out/): name -> [path from the repository root, sha256 prefix]."""
    root = os.getcwd()
    out = {}
    for name, mod in sorted(sys.modules.items()):
        f = getattr(mod, "__file__", None)
        if f and os.path.abspath(f).startswith(os.path.join(root, "out") + os.sep):
            out[name] = [os.path.relpath(f, root), hashlib.sha256(Path(f).read_bytes()).hexdigest()[:12]]
    return out


def score(out, a):
    import adni_anchors as A
    import own_parts as O
    import shared_measures as SM

    t0 = time.time()
    found = paths(a.adni)
    codes, missing, (n_train, n_new) = B.load(found)
    log = lambda s: print(s, flush=True)  # noqa: E731
    log(f"loaded {sorted(codes)}; missing {missing}; {n_train} training and {n_new} new subjects")
    absent = [g for g in NEEDED if not all(f"{g}_s{s}" in codes for s in SEEDS)]
    if absent:
        raise SystemExit(f"missing exports for {absent}: gate G1 needs every seed of C and of the 64-unit codes")
    reps, ids = A.representations({k: str(found[k]) for k in codes}, {}, [], a.bank2)
    for k, (tr, ne) in codes.items():  # the split and the readout read the same arrays
        if not (np.array_equal(np.asarray(reps[k][3], np.float64), tr)
                and np.array_equal(np.asarray(reps[k][4], np.float64), ne)):
            raise SystemExit(f"{k}: batches.load and adni_anchors.representations disagree")
    values, near, _ = A.load_anchors(a.anchors, manifest=a.manifest)
    main = {s for s in values if s in near}
    raw, cols, _ = SM.raw_measures(a.anchors, a.freesurfer)
    names, rows_tr, rows_he, x_tr, x_he, _, _ = O.table(raw, cols, ids[0], ids[1], main)
    log(f"loaded the table: {len(names)} measures; {len(rows_tr)} training and {len(rows_he)} held-out subjects")
    result = {"subjects": {"train": n_train, "new": n_new, "readout_train": len(rows_tr),
                           "readout_heldout": len(rows_he)}, "missing": missing, "loaded": sorted(codes)}

    def save(r):
        Path(out).write_text(json.dumps(result | r, indent=1, default=float))

    result |= analyse(codes, n_train, reps, rows_tr, rows_he, x_tr, x_he, names, save=save, log=log)
    result["modules"] = study_modules()
    result["seconds"] = round(time.time() - t0)
    save({})
    log(f"SCORE {out}")


# --- the rules (PC or cluster) ---------------------------------------------------------------------------------------


def margins_from(m, key=C.RULE_SET):
    """noise240.py's margins (sim/margins.json's "margins") on the rule's subjects, per table."""
    return {t: {k: round(float(v), 6) for k, v in m[f"{t} {key}"].items()} for t, _ in C.TABLES}


def verdicts(table, an, group="C"):
    """Gate S_J, rules K and J and the reading on one table, for C (the rules) or CV (the replica, described)."""
    pre = "" if group == "C" else f"{group}_"
    m = MARGINS[table]
    sj = C.gate_sj({"J": an["M"][f"{group}_J"], "J20": an["M"][f"{group}_J20"]})
    k = C.verdict_k(an["delta"][f"{pre}K"][C.RULE_SET], m["m_K"])
    j_name = f"{pre}J" if sj else f"{pre}J20"
    j = C.verdict_j(an["delta"][j_name][C.RULE_SET], m["m_J"] if sj else m["m_J20"])
    out = {"S_J": sj, "K": k, "J": j, "J read with": "J" if sj else "J20", "reading": C.reading(k, j)}
    if not sj and j == "adds nothing":
        out["caveat"] = (f"read with J20, whose power is low: under N1 at q = 6 it read \"adds\" in "
                         f"{J20_POWER[table]:.0%} of draws (NOTES)")
    return out


def fmt(s, signed=False):
    f = "{:+.4f}" if signed else "{:.4f}"
    return f"{f.format(s['point'])} [{f.format(s['lo'])}, {f.format(s['hi'])}]"


def rules(score_path, summary_path=None):
    sc = json.loads(Path(score_path).read_text())
    g = sc.get("gates", {})
    passed = {k: bool(g.get(k, {}).get("pass")) for k in ("G1", "G2")}
    an = sc.get("anatomy", {})
    res = {"gates": passed, "margins": MARGINS, "tables": {}, "replica": {}}
    lines = ["Stage 240: do the 2 mm 20-unit contrastive seeds' seed-specific directions carry anatomy? (rules in "
             "causal/stage240/NOTES.md, with correction 1)",
             f"gates: G1 (the readout, within {GATE_G1}) {'pass' if passed['G1'] else 'FAIL'}"
             + (f" (largest gap {max(g['G1']['gaps'].values()):.6f})" if g.get("G1", {}).get("gaps") else "")
             + f"; G2 (the split, within {GATE_G2}) {'pass' if passed['G2'] else 'FAIL'}"
             + (f" (largest gap {max(g['G2']['gaps'].values()):.6f})" if g.get("G2", {}).get("gaps") else ""),
             "margins (noise240.py, 200 N0 draws; held-out subjects): "
             + "; ".join(f"{t} m_K {m['m_K']:.3f} m_J {m['m_J']:.3f} m_J20 {m['m_J20']:.3f}" for t, m in MARGINS.items())]
    read = all(passed.values())
    if not read:
        lines.append("a gate failed: nothing is read (the rules' 'Gates')")
    for table, _ in C.TABLES:
        if table not in an:
            continue
        a = an[table]
        lines.append(f"{'whole table' if table == 'whole' else 'own parts (k = 5)'}: {a['readable']} readable measures; "
                     f"held-out subjects")
        lines.append("   M: " + ", ".join(f"{lab} {fmt(a['M'][grp][C.RULE_SET])}" for lab, grp in
                                          (("W", "C"), ("S", "C_S"), ("O", "C_O"), ("J", "C_J"), ("J20", "C_J20"))
                                          if grp in a["M"]))
        if "C_J" in a["M"]:
            v = verdicts(table, a)
            lines.append(f"   rule K: Δ_K (S − W) {fmt(a['delta']['K'][C.RULE_SET], True)} -> {v['K']}")
            lines.append(f"   gate S_J: M(J) {a['M']['C_J'][C.RULE_SET]['point']:.4f}, M(J20) "
                         f"{a['M']['C_J20'][C.RULE_SET]['point']:.4f} -> {'pass' if v['S_J'] else 'fails: rule J reads J20'}")
            jn = "J" if v["S_J"] else "J20"
            lines.append(f"   rule J: Δ_J ({jn} − W) {fmt(a['delta'][jn][C.RULE_SET], True)} -> {v['J']}"
                         + (f" ({v['caveat']})" if "caveat" in v else ""))
            if read:
                res["tables"][table] = v
                lines.append(f"   READING: K {v['K']}, J {v['J']}: {v['reading']}"
                             + (" (weak: rule J read with J20)" if "caveat" in v else ""))
            else:
                lines.append("   (not read: a gate failed)")
    lines.append("described:")
    n = sc.get("subjects", {})
    who = {"all": f"all {n['readout_train'] + n['readout_heldout']}" if n else "all",
           "train": f"the {n['readout_train']} training" if n else "the training"}
    for table, _ in C.TABLES:
        if table not in an:
            continue
        a, d = an[table], an[table]["delta"]
        for key in ("all", "train"):
            if "K" in d and key in d["K"]:
                lines.append(f"   {table}, {who[key]} subjects: "
                             f"Δ_K {fmt(d['K'][key], True)}, Δ_J {fmt(d['J'][key], True)}, "
                             f"M(W) {a['M']['C'][key]['point']:.4f}, M(O) {a['M']['C_O'][key]['point']:.4f}")
        for name, what in (("O_vs_noise", "O − noise"), ("J20", "J20 − W"), ("J_vs_J20", "J − J20"),
                           ("J_vs_c64", "J − the 64-unit codes")):
            if name in d:
                lines.append(f"   {table}, held-out: {what} {fmt(d[name][C.RULE_SET], True)}")
        if "c64" in a["M"]:
            lines.append(f"   {table}, held-out: M(64-unit codes) {fmt(a['M']['c64'][C.RULE_SET])}, M(noise) "
                         f"{fmt(a['M']['noise'][C.RULE_SET])}, M(image) {fmt(a['M']['image'][C.RULE_SET])}")
        h = sc.get("heldout_only", {}).get(table)
        if h:
            lines.append(f"   {table}, readout fitted on the {sc['heldout_only']['subjects']} held-out subjects alone: "
                         + ", ".join(f"M({lab}) {h['M'][grp]['point']:.4f}" for lab, grp in
                                     (("W", "C"), ("S", "C_S"), ("J", "C_J")))
                         + f"; Δ_K {fmt(h['delta']['K'], True)}, Δ_J {fmt(h['delta']['J'], True)}")
        if "CV_J" in a["M"]:
            v = verdicts(table, a, "CV")
            res["replica"][table] = v
            jn = "CV_J" if v["S_J"] else "CV_J20"
            lines.append(f"   {table}, CV (stage 220's V100 seeds; the same rules, described): M(W) "
                         f"{a['M']['CV'][C.RULE_SET]['point']:.4f}; Δ_K {fmt(d['CV_K'][C.RULE_SET], True)} -> {v['K']}; "
                         f"Δ_J{'' if v['S_J'] else ' (J20)'} {fmt(d[jn][C.RULE_SET], True)} -> {v['J']}: {v['reading']}")
        for name in ("K", "J"):
            if name in a.get("movers", {}):
                lines.append(f"   {table}, the measures that move most in Δ_{name}: "
                             + ", ".join(f"{n} {x:+.3f}" for n, x in a["movers"][name]))
    for grp, rows in sc.get("split", {}).items():
        lines.append(f"   split {grp}: " + "; ".join(
            f"seed {s} own {r['own']['train']:.3f} -> {r['own']['new']:.3f} (drop {r['own']['drop']:+.3f}), cross-seed "
            f"{np.mean(r['cross_seed']):.3f}" for s, r in rows.items()))
    text = "\n".join(lines) + "\n"
    if summary_path:
        Path(summary_path).write_text(text)
    print(text, end="")
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("out")
    for flag in ("--adni", "--bank2", "--anchors", "--freesurfer", "--manifest"):
        s.add_argument(flag, required=True)
    r = sub.add_parser("rules")
    r.add_argument("score")
    r.add_argument("--summary")
    a = p.parse_args()
    if a.cmd == "score":
        score(a.out, a)
    else:
        rules(a.score, a.summary)


if __name__ == "__main__":
    main()

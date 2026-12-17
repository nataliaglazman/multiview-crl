"""Stage 189: do nearest-neighbour code batches make the 2 mm contrastive code memorise, and its seeds disagree?
Torch-free. Rules in causal/stage189/NOTES.md, written before any of this stage's runs. Stage 188's memorisation
measure (memorisation.py) and stage 184's cross-seed agreement (seed_stability.py) are used unchanged, from copies
beside this file.

Arms: C, stage 131's code-batch codes (seeds 42, 1, 2); U, the same recipe with uniform batches (this stage); R, one
code-batch replica of seed 42 (this stage, described).

  python batches.py score OUT --adni DIR                                                    # cluster, CPU
  python batches.py rules SCORE --sim188 SIM --sim184 SIM --score188 SCORE [--finals TXT] [--summary TXT]   # PC
"""

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np

import memorisation as M
import seed_stability as S

SEEDS = (42, 1, 2)
RUN_C = "adni_n4_96_codebatch_predict1_c20_20k_j3_s{}"
RUN_U = "adni_n4_96_uniform_predict1_c20_20k_j3_s{}"
RUN_R = "adni_n4_96_codebatch_predict1_c20_20k_j3_r189_s42"
GATE_G = 0.005  # C's recomputed own-part drops against stage 188's
M_B = 0.08  # rule B's margin: stage 188's simulation, two equally memorising arms of three seeds (95th pct .053/.076)
MIN_U = 2  # gate T: uniform seeds trained and exported


def paths(root):
    """label -> export: C (stage 131), U and R (this stage), and stage 175's 64-unit autoencoders (described)."""
    root = Path(root)
    out = {f"C_s{s}": root / "stage131" / "exports" / f"{RUN_C.format(s)}.npz" for s in SEEDS}
    out.update({f"U_s{s}": root / "stage189" / "exports" / f"{RUN_U.format(s)}.npz" for s in SEEDS})
    out["R_s42"] = root / "stage189" / "exports" / f"{RUN_R}.npz"
    out.update({f"AE_s{s}": root / "stage175" / f"ae96_u64_s{s}" / "trained.npz" for s in SEEDS})
    return out


def load(paths_):
    """label -> (training (2, n, d), new (2, m, d)) for every export that exists, after checking that all hold the same
    subjects in one order (training, then validation and test, as stage 188 reads them)."""
    codes, ids, missing = {}, None, []
    for label, path in paths_.items():
        if not Path(path).exists():
            missing.append(label)
            continue
        with np.load(path) as d:
            these = (d["ids_train"].astype(str), np.concatenate([d["ids_val"], d["ids_test"]]).astype(str))
            train = np.asarray(d["code_train"], dtype=np.float64)
            new = np.concatenate([d["code_val"], d["code_test"]], axis=1).astype(np.float64)
        if ids is None:
            ids = these
        elif not (np.array_equal(ids[0], these[0]) and np.array_equal(ids[1], these[1])):
            raise SystemExit(f"{path}: its subjects differ from the first export's")
        if train.shape[0] != 2 or not (np.isfinite(train).all() and np.isfinite(new).all()):
            raise SystemExit(f"{path}: expected two views of finite codes, got {train.shape}")
        codes[label] = (train, new)
    if ids is None:
        raise SystemExit("no export found")
    return codes, missing, (len(ids[0]), len(ids[1]))


def arm(codes, side):
    return [k for k in codes if S.side_of(k) == side]


def memorised(codes, n_train):
    """Stage 188's measure for C and U (each seed's own part against the other seeds of its arm), and R's row with
    stage 131's seeds 1 and 2 as the other seeds."""
    labels = M.fold_labels(n_train)
    out = {}
    for side in ("C", "U"):
        group = {int(k.split("_s")[1]): codes[k] for k in arm(codes, side)}
        if len(group) >= 2:
            t = time.time()
            out[side] = M.measure(group, labels)
            for seed, r in out[side].items():
                print(M.seed_line(f"{side} seed {seed}", r), flush=True)
            print(f"memorisation {side}: {time.time() - t:.0f} s", flush=True)
    if "R_s42" in codes and {"C_s1", "C_s2"} <= set(codes):
        rows = M.measure({42: codes["R_s42"], 1: codes["C_s1"], 2: codes["C_s2"]}, labels)
        out["R"] = {"42": rows["42"]}
        print(M.seed_line("R seed 42", rows["42"]), flush=True)
    return out


def plan_of(labels):
    """Every ordered pair within C and within U; R with each C seed both ways; each autoencoder onto every C and U."""
    side = {s: [k for k in labels if S.side_of(k) == s] for s in ("C", "U", "R", "AE")}
    plan = {i: [j for j in side[s] if j != i] for s in ("C", "U") for i in side[s]}
    for r in side["R"]:
        plan[r] = list(side["C"])
        for i in side["C"]:
            plan[i] = plan[i] + [r]
    for i in side["AE"]:
        plan[i] = side["C"] + side["U"]
    return {i: t for i, t in plan.items() if t}


def summary_of(pairs, pred, targ, readout="kernel", stat="a"):
    vals = [S.view_mean(rec, readout, stat) for (i, j), rec in pairs.items() if pred(i) and targ(j)]
    if not vals:
        return None
    return {"median": float(np.median(vals)), "min": float(np.min(vals)), "max": float(np.max(vals)), "n": len(vals)}


def agreement(codes):
    """Stage 184's a over all subjects for every planned pair; rule S's cell (U against C) and the described reads."""
    whole = {k: np.concatenate(v, axis=1) for k, v in codes.items()}
    n = next(iter(whole.values())).shape[1]
    pairs, boots, _ = S.plan_pairs(whole, plan_of(list(whole)), S.fold_list(n), S.counts_of(n), S.READOUTS, log=True)
    side = S.side_of
    cell = S.comparison(pairs, boots, "U", "C") if len(arm(codes, "U")) >= MIN_U and len(arm(codes, "C")) >= 2 else None
    described = {
        "R_with_C42": summary_of(pairs, lambda i: i in ("R_s42", "C_s42"), lambda j: j in ("R_s42", "C_s42")),
        "C1_C2_predict_R": summary_of(pairs, lambda i: i in ("C_s1", "C_s2"), lambda j: j == "R_s42"),
        "R_predicts_C1_C2": summary_of(pairs, lambda i: i == "R_s42", lambda j: j in ("C_s1", "C_s2")),
        "AE_to_C": summary_of(pairs, lambda i: side(i) == "AE", lambda j: side(j) == "C"),
        "AE_to_U": summary_of(pairs, lambda i: side(i) == "AE", lambda j: side(j) == "U"),
        "AE_to_C_linear": summary_of(pairs, lambda i: side(i) == "AE", lambda j: side(j) == "C", "linear"),
        "AE_to_U_linear": summary_of(pairs, lambda i: side(i) == "AE", lambda j: side(j) == "U", "linear"),
    }
    return cell, described, S.flatten(pairs)


def score(out, root):
    codes, missing, (n_train, n_new) = load(paths(root))
    print(f"loaded {sorted(codes)}; missing {missing}; {n_train} training and {n_new} new subjects", flush=True)
    result = {"subjects": {"train": n_train, "new": n_new}, "missing": missing, "loaded": sorted(codes)}
    result["memorisation"] = memorised({k: v for k, v in codes.items() if S.side_of(k) != "AE"}, n_train)
    Path(out).write_text(json.dumps(result, indent=1))
    cell, described, pairs = agreement(codes)
    result["agreement"] = {"cell": cell, "described": described}
    result["pairs"] = pairs
    Path(out).write_text(json.dumps(result, indent=1))
    if cell:
        print(f"rule S cell: D (U - C) {cell['D']}", flush=True)
    print(f"SCORE {out}")


# --- the rules (PC) ----------------------------------------------------------------------------------------------------


def verdict_b(drops_c, drops_u, margin=M_B):
    med_c, med_u = float(np.median(drops_c)), float(np.median(drops_u))
    delta = med_c - med_u
    if abs(delta) < margin:
        return "not the code batches", delta
    if delta <= -margin:
        return "uniform batches memorise more", delta
    if med_u <= med_c / 2:
        return "code batches drive the memorising", delta
    return "partly", delta


def verdict_s(d, margin):
    if abs(d["point"]) < margin:
        return "no difference beyond seed noise"
    if d["point"] >= margin and d["lo"] > 0:
        return "uniform batches agree more"
    if d["point"] <= -margin and d["hi"] < 0:
        return "uniform batches agree less"
    return "unresolved"


FINAL = re.compile(r"val top-1 ([0-9.]+) \(train ([0-9.]+)\).*held-out loss ([0-9.]+)")
LOSS = re.compile(r"^step +20000 global ([0-9.]+)")


def finals_of(text):
    """RUN: line -> {run: {new, train, heldout, loss}} from the job's finals.txt (each run's step-20,000 lines)."""
    out = {}
    for line in text.splitlines():
        if ": " not in line:
            continue
        run, rest = line.split(": ", 1)
        m, l = FINAL.search(rest), LOSS.search(rest)
        rec = out.setdefault(run, {})
        if m and "train" not in rec:
            rec.update(new=float(m[1]), train=float(m[2]), heldout=float(m[3]))
        if l:
            rec["loss"] = float(l[1])
    return out


def fmt(s):
    return f"{s['median']:.3f} ({s['min']:.3f}–{s['max']:.3f}, {s['n']})" if s else "–"


def rules(score_path, sim188_path, sim184_path, score188_path, finals_path=None, summary_path=None):
    sc = json.loads(Path(score_path).read_text())
    d_star = M.d_star(json.loads(Path(sim188_path).read_text()))
    margin = S.null_margin(json.loads(Path(sim184_path).read_text()))["adni"]["margin"]
    ref = json.loads(Path(score188_path).read_text())["groups"]["contrastive_2mm"]["seeds"]
    mem = sc["memorisation"]
    c, u, r = mem.get("C", {}), mem.get("U", {}), mem.get("R", {})
    lines = [f"Stage 189: do code batches make the 2 mm contrastive code memorise? (rules in causal/stage189/NOTES.md); "
             f"{score_path}", f"subjects: {sc['subjects']}; missing exports: {sc['missing'] or 'none'}",
             f"d* (stage 188) {d_star:.3f}; margin for D (stage 184) {margin:.3f}; m_B {M_B:.2f}", ""]
    gaps = {s: abs(c[s]["own"]["drop"] - ref[s]["own"]["drop"]) for s in ref if s in c}
    gate_g = len(gaps) == len(SEEDS) and max(gaps.values()) <= GATE_G
    gate_t = len(u) >= MIN_U
    lines.append(f"gate G (C's drops against stage 188's, within {GATE_G}): "
                 + ("passes" if gate_g else "FAILS") + f" (largest gap {max(gaps.values()) if gaps else float('nan'):.4f})")
    lines.append(f"gate T (at least {MIN_U} uniform seeds): " + ("passes" if gate_t else "FAILS") + f" ({len(u)})")
    v = {"gate_G": gate_g, "gate_T": gate_t}
    for side, rows in (("C", c), ("U", u), ("R", r)):
        for seed, row in rows.items():
            lines.append("   " + M.seed_line(f"{side} seed {seed}", row))
    if gate_g and gate_t:
        b, delta = verdict_b([x["own"]["drop"] for x in c.values()], [x["own"]["drop"] for x in u.values()])
        v["B"], v["delta_B"] = b, delta
        lines += ["", f"RULE B: {b.upper()} (Δ_B = C's median own-part drop − U's = {delta:+.3f})",
                  f"   stage 188's rule M on U alone (described): {M.verdict_m(u, d_star)}"]
        cell = sc["agreement"]["cell"]
        s = verdict_s(cell["D"], margin)
        v["S"], v["D_U"] = s, cell["D"]
        d = cell["D"]
        lines += [f"RULE S: {s.upper()} (D_U = U's median a − C's = {d['point']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}])",
                  f"   a K′: U {fmt_arm(cell['C'])}; C {fmt_arm(cell['A'])}",  # comparison's "C" is U, "A" is C
                  f"   other differences (points): " + ", ".join(f"{k} {x:+.3f}" for k, x in cell["D_points"].items())]
    else:
        v["B"] = v["S"] = "not read"
        lines += ["", "RULES B and S: NOT READ (a gate fails)"]
    dsc = sc["agreement"]["described"]
    lines += ["", "described:",
              f"   R and stage 131's seed 42, both ways: a {fmt(dsc['R_with_C42'])}",
              f"   R predicting seeds 1, 2: {fmt(dsc['R_predicts_C1_C2'])}; seeds 1, 2 predicting R: "
              f"{fmt(dsc['C1_C2_predict_R'])}; C's own pairs: {fmt_arm(sc['agreement']['cell']['A']) if sc['agreement']['cell'] else '–'}",
              f"   64-unit autoencoders predicting C: {fmt(dsc['AE_to_C'])} (ridge {fmt(dsc['AE_to_C_linear'])}); "
              f"U: {fmt(dsc['AE_to_U'])} (ridge {fmt(dsc['AE_to_U_linear'])})"]
    if r:
        lines.append(f"   R's own-part drop {r['42']['own']['drop']:+.3f} against stage 188's seed 42 "
                     f"{ref['42']['own']['drop']:+.3f}")
    if finals_path and Path(finals_path).exists():
        lines.append("   step 20,000 (top-1 new / training subjects, held-out loss, training loss):")
        for run, rec in finals_of(Path(finals_path).read_text()).items():
            lines.append(f"      {run}: {rec.get('new', float('nan')):.3f} / {rec.get('train', float('nan')):.3f}, "
                         f"{rec.get('heldout', float('nan')):.3f}, {rec.get('loss', float('nan')):.3f}")
    text = "\n".join(lines) + "\n"
    print(text, end="")
    if summary_path:
        Path(summary_path).write_text(text)
        Path(summary_path).with_suffix(".json").write_text(json.dumps(v, indent=1))
    return v


def fmt_arm(arm_):
    k = arm_["kernel"]["a"]
    return f"{k['median']:.3f} ({k['min']:.3f}–{k['max']:.3f})"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("out")
    s.add_argument("--adni", required=True, help="the cluster checkout's out/burden_feasibility_20261102/adni")
    r = sub.add_parser("rules")
    r.add_argument("score")
    r.add_argument("--sim188", required=True)
    r.add_argument("--sim184", required=True)
    r.add_argument("--score188", required=True)
    r.add_argument("--finals")
    r.add_argument("--summary")
    a = ap.parse_args()
    if a.cmd == "score":
        score(a.out, a.adni)
    else:
        rules(a.score, a.sim188, a.sim184, a.score188, a.finals, a.summary)


if __name__ == "__main__":
    main()

"""Stage 193 (rules in causal/stage193/NOTES.md, written 12 Dec about 22:08, before this code or any result): a learning
curve of the 2 mm 20-unit contrastive code from stage 189's checkpoints. Anatomy (stage 187's readout, unchanged) and
memorisation (stage 188's measure, unchanged) at every 2,000 steps; rule F (does anatomy fall after its peak?) and rule M
at each step.

    python curve.py score OUT.json --exports DIR --exports189 DIR --exports20 DIR --ae-dir157 DIR --logs DIR
        --bank2 DIR --anchors CSV --freesurfer CSV --manifest CSV                     # cluster
    python curve.py rules SCORE.json --s187 JSON --s189 JSON [--summary TXT]          # PC

Run with PYTHONPATH=<stage193>:<stage187>[:<stage90>]:out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
(stage 187's modules: its readout, stage 185's width.py and stage 188's memorisation.py). Everything written is an
aggregate over subjects.
"""

import argparse
import json
from pathlib import Path

import numpy as np

STEPS = tuple(range(2000, 20001, 2000))
FINAL = STEPS[-1]
SEEDS = (42, 1, 2)
VIEWS = ("T1", "FLAIR")
U_RUN = "adni_n4_96_uniform_predict1_c20_20k_j3_s{s}"
R_RUN = "adni_n4_96_codebatch_predict1_c20_20k_j3_r189_s42"
RUNS = {**{("u", s): U_RUN.format(s=s) for s in SEEDS}, ("r", 42): R_RUN}
REFERENCE = ("c20", "ae20")
SEED = 181  # stage 181's resamples, as stage 187
D_STAR = 0.027  # stage 188's rule M
SHIFT, LEVEL, LEVEL_INTERVAL = 0.03, 0.01, 0.03  # stage 187's rules J and L
REPLICA_M = 0.002  # stage 187's replica tolerance
REPLICA_DROP = 0.005  # stage 189's gate G
EXPORT_TOL = 1e-4


def ckpt(run, step):
    return f"{run}_step{step:05d}"


def label(arm, step, s):
    return f"{arm}{step:05d}_s{s}"


def group(arm, step):
    return f"{arm}{step:05d}"


def group_labels(g, present=None):
    """A group (u02000, r20000, c20, ae20, image) -> its labels, only those in ``present`` if given."""
    if g == "image":
        out = ["image"]
    elif g in REFERENCE:
        out = [f"{g}_s{s}" for s in SEEDS]
    else:
        out = [f"{g}_s{s}" for s in (SEEDS if g[0] == "u" else (42,))]
    return [x for x in out if present is None or x in present]


def groups():
    return [group(arm, st) for arm in ("u", "r") for st in STEPS] + list(REFERENCE) + ["image"]


def code_paths(a):
    """label -> export, for every checkpoint export present and the step-20,000 references."""
    out = {}
    for s in SEEDS:
        out[f"c20_s{s}"] = f"{a.exports20}/adni_n4_96_codebatch_predict1_c20_20k_j3_s{s}.npz"
        out[f"ae20_s{s}"] = f"{a.ae20}/ae96_u20_s{s}/trained.npz"
    for (arm, s), run in RUNS.items():
        for st in STEPS:
            out[label(arm, st, s)] = f"{a.exports}/{ckpt(run, st)}.npz"
    return {k: v for k, v in out.items() if Path(v).exists()}


def expected():
    return sorted([label(arm, st, s) for (arm, s) in RUNS for st in STEPS]
                  + [f"{g}_s{s}" for g in REFERENCE for s in SEEDS])


def summary(point, samples):
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return {"point": float(point), "lo": float(lo), "hi": float(hi)}


def export_check(exports, exports189):
    """Gate E: each run's step-20,000 checkpoint export against stage 189's export of model.pt; and every checkpoint
    export's recorded step against its name."""
    out = {}
    for (arm, s), run in RUNS.items():
        new, old = Path(exports) / f"{ckpt(run, FINAL)}.npz", Path(exports189) / f"{run}.npz"
        row = {"steps_ok": True}
        for st in STEPS:
            p = Path(exports) / f"{ckpt(run, st)}.npz"
            if p.exists() and int(json.loads(str(np.load(p)["meta"]))["step"]) != st:
                row["steps_ok"] = False
        if not (new.exists() and old.exists()):
            row.update({"pass": False, "why": "missing"})
        else:
            a, b = np.load(new), np.load(old)
            same_ids = all(np.array_equal(a[f"ids_{k}"], b[f"ids_{k}"]) for k in ("train", "val", "test"))
            gap = max(float(np.max(np.abs(a[f"code_{k}"] - b[f"code_{k}"]))) for k in ("train", "val", "test"))
            row.update({"ids": bool(same_ids), "max_gap": gap, "pass": bool(same_ids and gap <= EXPORT_TOL)})
        row["pass"] = bool(row["pass"] and row["steps_ok"])
        out[f"{arm}_s{s}"] = row
    return out


def read(reps, rows_tr, rows_he, y, folds, idx, idx_he):
    """Stage 187's retrain.read (the kernel readout), plus R2 over the readout-training subjects alone."""
    import adni_anchors as A
    import recross as RC

    n_tr = len(rows_tr)
    r2, boot, r2t, r2h, booth = {}, {}, {}, {}, {}
    for lab, rep in reps.items():
        for v, view in enumerate(VIEWS):
            x = np.concatenate([np.asarray(rep[3][v], dtype=np.float64)[rows_tr],
                                np.asarray(rep[4][v], dtype=np.float64)[rows_he]])
            _, pred = RC.cross_predict(x, y, folds, standardize_y=False)
            k = pred["kernel"]
            r2.setdefault(lab, {})[view] = {"kernel": A.r2(y, k)}
            boot[(lab, view)] = A.boot_r2(y, k, idx)
            r2t.setdefault(lab, {})[view] = {"kernel": A.r2(y[:n_tr], k[:n_tr])}
            r2h.setdefault(lab, {})[view] = {"kernel": A.r2(y[n_tr:], k[n_tr:])}
            booth[(lab, view)] = A.boot_r2(y[n_tr:], k[n_tr:], idx_he)
    return r2, boot, r2t, r2h, booth


def statistics(r2, boot, r2t, r2h, booth, readable):
    """M per group (width.per_measure: per measure the seeds' median of the view-averaged R2, then the mean over the
    readable measures) over all subjects, the readout-training subjects and the held-out subjects."""
    import width as W

    out = {"readable": int(readable.sum()), "M": {}}
    for g in groups():
        labs = group_labels(g, r2)
        if not labs:
            continue
        p, s = W.per_measure(r2, boot, labs)
        ph, sh = W.per_measure(r2h, booth, labs)
        pt = np.median([np.mean([r2t[x][v]["kernel"] for v in VIEWS], axis=0) for x in labs], axis=0)
        held = sh[:, readable].mean(1)
        out["M"][g] = {"seeds": len(labs), "all": summary(p[readable].mean(), s[:, readable].mean(1)),
                       "train": float(pt[readable].mean()), "heldout": summary(ph[readable].mean(), held)}
        if g[0] == "u":
            out["M"][g]["heldout_samples"] = [round(float(x), 6) for x in held]
    return out


def memorisation(paths, n_train=None):
    """Stage 188's measure on U's three seeds at each step whose three exports exist."""
    import memorisation as MEM

    out = {}
    for st in STEPS:
        labs = {s: paths.get(label("u", st, s)) for s in SEEDS}
        if not all(labs.values()):
            out[str(st)] = {"skipped": f"{sum(map(bool, labs.values()))} of {len(SEEDS)} seeds exported"}
            continue
        codes, (n_tr, n_new) = MEM.load_group(labs)
        if n_train is not None and n_tr != n_train:
            raise SystemExit(f"step {st}: {n_tr} training subjects, not the bank's {n_train}")
        rows = MEM.measure(codes, MEM.fold_labels(n_tr))
        out[str(st)] = {"subjects": {"train": n_tr, "new": n_new}, "seeds": {str(s): r for s, r in rows.items()},
                        "verdict": MEM.verdict_m(rows, D_STAR)}
        for s, r in rows.items():
            print(MEM.seed_line(f"memorisation step {st} seed {s}", r), flush=True)
    return out


def evaluations(log_dir):
    import retrain as RT

    out = {}
    for (arm, s), run in RUNS.items():
        p = Path(log_dir) / f"{run}.log"
        out[f"{arm}_s{s}"] = RT.parse_evaluations(p.read_text()) if p.exists() else []
    return out


def score(path, a):
    import adni_anchors as A
    import code_to_code as T
    import memorisation as MEM
    import own_parts as O
    import shared_measures as SM
    import width as W

    paths = code_paths(a)
    report = {"codes": sorted(paths), "missing": [x for x in expected() if x not in paths],
              "export_check": export_check(a.exports, a.exports189), "evaluations": evaluations(a.logs)}
    print(f"codes {len(paths)}; missing {report['missing']}; export check "
          f"{json.dumps({k: v['pass'] for k, v in report['export_check'].items()})}", flush=True)
    reps, ids = A.representations(paths, {}, [], a.bank2)
    values, near, _ = A.load_anchors(a.anchors, manifest=a.manifest)
    main = {s for s in values if s in near}
    raw, cols, _ = SM.raw_measures(a.anchors, a.freesurfer)
    names, rows_tr, rows_he, x_tr, x_he, _, _ = O.table(raw, cols, ids[0], ids[1], main)
    n_tr, n = len(rows_tr), len(rows_tr) + len(rows_he)
    folds, idx, idx_he = T.fold_list(n), A.boot_indices(n, seed=SEED), A.boot_indices(n - n_tr, seed=SEED)
    report["subjects"] = {"train": n_tr, "heldout": n - n_tr}
    report["measures"] = len(names)
    for k in (0, W.RULE_K):
        y_tr, y_he, _, _ = O.own(x_tr, x_he, k)
        y = np.vstack([y_tr, y_he])
        r2, boot, r2t, r2h, booth = read(reps, rows_tr, rows_he, y, folds, idx, idx_he)
        readable = np.maximum(r2["image"]["T1"]["kernel"], r2["image"]["FLAIR"]["kernel"]) >= W.READABLE
        key = "whole" if k == 0 else "own"
        report[key] = statistics(r2, boot, r2t, r2h, booth, readable)
        print(f"{key}: {report[key]['readable']} readable; M (all subjects) "
              f"{json.dumps({g: round(m['all']['point'], 4) for g, m in report[key]['M'].items()})}", flush=True)
        Path(path).write_text(json.dumps(report, indent=1))
    report["memorisation"] = memorisation(paths, MEM.N_TRAIN)
    Path(path).write_text(json.dumps(report, indent=1))
    print("SCORE", path, flush=True)


# --- the rules (PC) ------------------------------------------------------------------------------------------------


def peak(whole):
    """s*: the step at which U's M over the readout-training subjects is highest (the earliest on a tie)."""
    train = {st: whole["M"][group("u", st)]["train"] for st in STEPS}
    best = max(train.values())
    return min(st for st in STEPS if train[st] == best)


def delta_f(whole, s_star):
    a, b = whole["M"][group("u", s_star)], whole["M"][group("u", FINAL)]
    d = np.asarray(a["heldout_samples"]) - np.asarray(b["heldout_samples"])
    return summary(a["heldout"]["point"] - b["heldout"]["point"], d)


def verdict_f(d):
    if d["point"] >= SHIFT and d["lo"] > 0:
        return "falls"
    if abs(d["point"]) <= LEVEL and d["lo"] >= -LEVEL_INTERVAL and d["hi"] <= LEVEL_INTERVAL:
        return "level"
    return "unresolved"


def median_drop(mem, st):
    return float(np.median([r["own"]["drop"] for r in mem[str(st)]["seeds"].values()]))


def gates(rep, s187, s189):
    out = {}
    out["T"] = all(label("u", st, s) in rep["codes"] for st in STEPS for s in SEEDS)
    out["E"] = all(row["pass"] for row in rep["export_check"].values())
    gaps = {f"{key} {g}": abs(rep[key]["M"][g]["all"]["point"] - s187[key]["M"][g]["point"])
            for key in ("whole", "own") for g in REFERENCE}
    out["A"] = max(gaps.values()) <= REPLICA_M
    final = rep["memorisation"].get(str(FINAL), {})
    drops = {s: abs(final["seeds"][s]["own"]["drop"] - s189["memorisation"]["U"][s]["own"]["drop"])
             for s in map(str, SEEDS)} if "seeds" in final else {}
    out["G"] = bool(drops) and max(drops.values()) <= REPLICA_DROP
    return out, {"A": gaps, "G": drops}


def reading(f, s_star, mem):
    m_star, m_final = mem[str(s_star)]["verdict"], mem[str(FINAL)]["verdict"]
    grows = median_drop(mem, FINAL) - median_drop(mem, STEPS[0]) >= D_STAR
    if s_star == FINAL:
        return "explanation (3): anatomy still rising at step 20,000"
    if f == "falls" and m_final == "memorised" and m_star != "memorised":
        return "explanation (1): anatomy falls as the code memorises"
    if f == "level" and grows:
        return "explanation (2): anatomy level while memorisation grows"
    return (f"described as it comes (F {f}; rule M {m_star} at s*, {m_final} at 20,000; memorisation "
            f"{'grows' if grows else 'does not grow'} by d* from step 2,000)")


def fmt(s):
    return f"{s['point']:+.3f} [{s['lo']:+.3f}, {s['hi']:+.3f}]"


def rules(path, s187_path, s189_path, summary_path=None):
    rep = json.loads(Path(path).read_text())
    s187, s189 = json.loads(Path(s187_path).read_text()), json.loads(Path(s189_path).read_text())
    g, detail = gates(rep, s187, s189)
    lines = ["== Stage 193: the 20-unit contrastive code's learning curve (stage 189's checkpoints)",
             f"   subjects: {rep['subjects']['train']} readout-training + {rep['subjects']['heldout']} held-out; "
             f"{rep['whole']['readable']} readable whole measures, {rep['own']['readable']} own parts",
             f"   gate T (all 30 U checkpoints): {'passes' if g['T'] else 'FAILS'}; missing {rep['missing']}",
             "   gate E (step-20,000 exports = stage 189's): " + ("passes" if g["E"] else "FAILS") + "; "
             + "; ".join(f"{k} gap {v.get('max_gap', float('nan')):.1e}{'' if v['steps_ok'] else ' (step mismatch)'}"
                         for k, v in rep["export_check"].items()),
             f"   gate A (c20, ae20 M = stage 187's within {REPLICA_M}): {'passes' if g['A'] else 'FAILS'}; "
             + "; ".join(f"{k} {v:.4f}" for k, v in detail["A"].items()),
             f"   gate G (U drops at 20,000 = stage 189's within {REPLICA_DROP}): {'passes' if g['G'] else 'FAILS'}; "
             + "; ".join(f"s{k} {v:.4f}" for k, v in detail["G"].items())]
    v = {f"gate_{k}": bool(x) for k, x in g.items()}
    whole, mem = rep["whole"], rep["memorisation"]
    if all(g.values()):
        s_star = peak(whole)
        d = delta_f(whole, s_star)
        v["s_star"], v["delta_F"], v["F"] = s_star, d, verdict_f(d)
        v["M"] = {st: mem[str(st)]["verdict"] for st in STEPS}
        first = next((st for st in STEPS if v["M"][st] == "memorised"), None)
        v["first_memorised"] = first
        v["reading"] = reading(v["F"], s_star, mem)
        lines += [f"   RULE F: {v['F'].upper()}. s* = step {s_star:,} (picked on the readout-training subjects); "
                  f"Δ_F = M(s*) − M(20,000) on held-out subjects {fmt(d)}",
                  f"   RULE M by step: " + ", ".join(f"{st // 1000}k {x}" for st, x in v["M"].items())
                  + f"; first memorised: {first if first else 'none'}",
                  f"   Reading: {v['reading']}"]
    else:
        v["F"] = "not read (a gate fails)"
        lines.append("   RULE F: not read (a gate fails)")
    lines.append("   Described, per step (U: median of three seeds; R: seed 42 alone):")
    lines.append("     step   U whole M: all [95%], train, held-out | U own M: all, held-out | R whole all | "
                 "own-part drops s42/s1/s2 (rule M) | log top-1 val/train (U median)")
    ev = rep["evaluations"]
    for st in STEPS:
        u, r = whole["M"].get(group("u", st)), whole["M"].get(group("r", st))
        o = rep["own"]["M"].get(group("u", st))
        m = mem.get(str(st), {})
        drops = "/".join(f"{m['seeds'][str(s)]['own']['drop']:+.3f}" for s in SEEDS) if "seeds" in m else "n/a"
        val = [e["val"] for k in ev if k.startswith("u_") for e in ev[k] if e["step"] == st]
        tr = [e["train"] for k in ev if k.startswith("u_") for e in ev[k] if e["step"] == st]
        logs = f"{np.median(val):.3f}/{np.median(tr):.3f}" if val else "n/a"
        lines.append(f"     {st:>6} " + (f"{u['all']['point']:.3f} [{u['all']['lo']:.3f}, {u['all']['hi']:.3f}], "
                                         f"{u['train']:.3f}, {u['heldout']['point']:.3f}" if u else "n/a")
                     + " | " + (f"{o['all']['point']:.3f}, {o['heldout']['point']:.3f}" if o else "n/a")
                     + " | " + (f"{r['all']['point']:.3f}" if r else "n/a")
                     + f" | {drops} ({m.get('verdict', m.get('skipped', 'n/a'))}) | {logs}")
    for key in ("whole", "own"):
        refs = {x: rep[key]["M"][x] for x in (*REFERENCE, "image") if x in rep[key]["M"]}
        lines.append(f"   references, {key} (step 20,000): " + "; ".join(
            f"{x} all {m['all']['point']:.3f}, train {m['train']:.3f}, held-out {m['heldout']['point']:.3f}"
            for x, m in refs.items()))
    text = "\n".join(lines) + "\n"
    print(text, end="")
    if summary_path:
        Path(summary_path).write_text(text)
        Path(summary_path).with_suffix(".json").write_text(json.dumps(v, indent=1))
    return v


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("out", type=Path)
    for name in ("exports", "exports189", "exports20", "ae_dir157", "logs", "bank2", "anchors", "freesurfer",
                 "manifest"):
        s.add_argument(f"--{name.replace('_', '-')}", dest=name, required=True)
    r = sub.add_parser("rules")
    r.add_argument("score", type=Path)
    r.add_argument("--s187", required=True)
    r.add_argument("--s189", required=True)
    r.add_argument("--summary")
    a = ap.parse_args()
    if a.cmd == "score":
        a.ae20 = a.ae_dir157  # as stage 187: the 20-unit 2 mm autoencoders live in stage 157's folder
        score(a.out, a)
    else:
        rules(a.score, a.s187, a.s189, a.summary)


if __name__ == "__main__":
    main()

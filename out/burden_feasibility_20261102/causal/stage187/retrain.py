"""Stage 187 (rules in causal/stage187/NOTES.md: written 11 Dec about 13:15, amendment A1 13:20, amendment A2 12 Dec
09:27, all before any of this stage's results): do the 2 mm contrastive recipe's shifts and rotations cost its 64-unit
code anatomy (rule J), and were its 512-unit codes under-trained (rule L)? Stage 185's pipeline (stage 181 part B's
readout and targets) with the retrained codes (B1: 64 units without moves; B2: stage 150's 512-unit runs, 20,000 more
steps) beside stage 150's codes and the autoencoders; stage 186's groups; stage 188's memorisation measure and the
training logs' evaluations (described).

    python retrain.py score OUT.json --exports187 DIR --logs DIR --exposure JSON --labels NPZ --exports20 DIR
        --exports150 DIR --ae-dir157 DIR --ae-wide DIR --bank2 DIR --anchors CSV --freesurfer CSV --manifest CSV  # cluster
    python retrain.py rules SCORE.json --s185 JSON [--summary TXT]                                               # PC

Pinned beside this file: stage 185's modules, stage 186's edge.py and stage 188's memorisation.py. Everything written is
an aggregate over subjects (per-measure R2, agreement shares, the run logs' evaluation lines). Run from the repo root with
PYTHONPATH=<stage187>[:<stage90>]:out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np

import adni_anchors as A
import code_to_code as T
import edge as E
import recross as RC
import width as W

VIEWS = ("T1", "FLAIR")
SEEDS = W.SEEDS
SEED = 181  # stage 181's resamples (the replica)
REPLICA = 0.002
MIN_SEEDS = 2
SHIFT, LEVEL, LEVEL_INTERVAL = 0.03, 0.01, 0.03
D_STAR_188 = 0.027  # stage 188's d*, simulated for 20-unit codes: quoted, not used for a verdict
ARMS = {  # retrained group -> (its stage 187 folder, its run name)
    "b1": ("noaug64", "adni_n4_96_codebatch_predict1_c64_20k_j0_s{s}"),
    "b2": ("long512", "adni_n4_96_codebatch_predict1_c512_40k_j3_s{s}"),
}
STAGE150_RUN = "adni_n4_96_codebatch_predict1_c{w}_20k_j3_s{s}"
NAMES = {"b1": "B1 (64 units, no moves)", "b2": "B2 (512 units, 40,000 steps)"}
CONTRASTS = {  # name -> (minuend, subtrahend)
    "J": ("b1", "c64"),
    "L": ("b2", "c512"),
    "D_b1": ("ae64", "b1"),
    "D_b2": ("ae512", "b2"),
}
REFERENCE = ("c64", "c512", "ae64", "ae512")  # the replica gate's codes
GROUPS = ("c20", "c64", "c512", "ae20", "ae64", "ae512", "b1", "b2")
MEMORISATION = ("c64", "b1", "c512", "b2", "ae64", "ae512")
LOGGED = ("c64", "b1", "c512", "b2")
EVAL = re.compile(r"^step\s+(\d+) val top-1 ([0-9.]+) \(train ([0-9.]+)\).*?held-out loss ([0-9.]+)")


def summary(point, samples):
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return {"point": float(point), "lo": float(lo), "hi": float(hi)}


def labs(group, present=None):
    """A group (c64, ae512, b1, ...) -> its seed labels, only those in ``present`` if given."""
    if group in ARMS:
        out = [f"{group}_s{s}" for s in SEEDS]
    else:
        m = re.fullmatch(r"(c|ae)(\d+)", group)
        out = W.labels(m[1], int(m[2]))
    return [x for x in out if present is None or x in present]


def code_paths(a):
    """label -> export: stage 185's codes (width.code_paths) and the retrained seeds whose exports exist."""
    out = W.code_paths(a)
    for group, (arm, run) in ARMS.items():
        for s in SEEDS:
            p = Path(a.exports187) / arm / "exports" / f"{run.format(s=s)}.npz"
            if p.exists():
                out[f"{group}_s{s}"] = str(p)
    return out


def run_name(group, s):
    return ARMS[group][1].format(s=s) if group in ARMS else STAGE150_RUN.format(w=int(group[1:]), s=s)


def parse_evaluations(text):
    """A run log's evaluation rows: step, validation and training top-1, held-out loss."""
    rows = []
    for line in text.splitlines():
        m = EVAL.match(line)
        if m:
            rows.append({"step": int(m[1]), "val": float(m[2]), "train": float(m[3]), "heldout_loss": float(m[4])})
    return rows


def evaluations(log_dir):
    out = {}
    for g in LOGGED:
        for s in SEEDS:
            p = Path(log_dir) / f"{run_name(g, s)}.log"
            out[f"{g}_s{s}"] = parse_evaluations(p.read_text()) if p.exists() else []
    return out


def memorisation(paths, n_train=None):
    """Stage 188's measure on each group whose three seeds are exported (described)."""
    import memorisation as MEM

    out = {}
    for g in MEMORISATION:
        group = {int(x.rsplit("_s", 1)[1]): paths[x] for x in labs(g, paths)}
        if len(group) < len(SEEDS):
            out[g] = {"skipped": f"{len(group)} of {len(SEEDS)} seeds exported"}
            continue
        codes, (n_tr, n_new) = MEM.load_group(group)
        if n_train is not None and n_tr != n_train:
            raise SystemExit(f"{g}: {n_tr} training subjects, not the bank's {n_train}")
        rows = MEM.measure(codes, MEM.fold_labels(n_tr))
        out[g] = {"subjects": {"train": n_tr, "new": n_new}, "seeds": rows}
        for s, r in rows.items():
            print(MEM.seed_line(f"memorisation {g} seed {s}", r), flush=True)
    return out


def read(reps, rows_tr, rows_he, y, folds, idx, idx_he):
    """Stage 185's cross-fitted readout per code and view: R2 and resamples over all subjects (as stage 185), and over
    the held-out subjects alone (as stage 181's held-out R2)."""
    n_tr = len(rows_tr)
    r2, boot, r2h, booth = {}, {}, {}, {}
    for label, rep in reps.items():
        for v, view in enumerate(VIEWS):
            x = np.concatenate([np.asarray(rep[3][v], dtype=np.float64)[rows_tr],
                                np.asarray(rep[4][v], dtype=np.float64)[rows_he]])
            _, pred = RC.cross_predict(x, y, folds, standardize_y=False)
            r2.setdefault(label, {})[view] = {ro: A.r2(y, pred[ro]) for ro in T.READOUTS}
            boot[(label, view)] = A.boot_r2(y, pred["kernel"], idx)
            r2h.setdefault(label, {})[view] = {"kernel": A.r2(y[n_tr:], pred["kernel"][n_tr:])}
            booth[(label, view)] = A.boot_r2(y[n_tr:], pred["kernel"][n_tr:], idx_he)
    return r2, boot, r2h, booth


def measure_sets(names, readable, box, pool, fossa_codes):
    """A1's groups as stage 186 drew them: the posterior fossa against the other placed measures, the pooling-exposure
    thirds, and the frontal poles (box-exposed), all among the readable measures."""
    g_box = E.groups_of(names, readable, box, "box")
    g_pool = E.groups_of(names, readable, pool, "pool")
    fossa = readable & np.array([n in fossa_codes for n in names])
    placed = readable & np.array([pool.get(n) is not None for n in names])
    return {"fossa": fossa, "rest": placed & ~fossa, "top": g_pool["top"], "bottom": g_pool["bottom"],
            "poles": g_box["exposed"]}


def set_stats(d, ds, names, sets):
    poles = sets["poles"]
    return {
        "fossa_vs_rest": E.group_stats(d, ds, {"fossa": sets["fossa"], "rest": sets["rest"]}, "fossa", "rest"),
        "pool": E.group_stats(d, ds, {"top": sets["top"], "bottom": sets["bottom"]}, "top", "bottom"),
        "poles": {"n": int(poles.sum()), **(summary(d[poles].mean(), ds[:, poles].mean(1)) if poles.sum() else {}),
                  "measures": {names[j]: float(d[j]) for j in np.flatnonzero(poles)}},
    }


def statistics(r2, boot, names, readable, sets):
    """M per group; rule J's Δ, rule L's ΔL and the D's over the readable measures and on A1's groups; ST128SV."""
    pm = {g: W.per_measure(r2, boot, labs(g, r2)) for g in GROUPS if labs(g, r2)}
    out = {"readable": int(readable.sum()), "seeds": {g: len(labs(g, r2)) for g in GROUPS}, "M": {}, "contrast": {},
           "sets": {}}
    for g, (p, s) in pm.items():
        out["M"][g] = summary(p[readable].mean(), s[:, readable].mean(1))
    for name, (x, y) in CONTRASTS.items():
        if x in pm and y in pm:
            d, ds = pm[x][0] - pm[y][0], pm[x][1] - pm[y][1]
            out["contrast"][name] = summary(d[readable].mean(), ds[:, readable].mean(1))
            out["sets"][name] = set_stats(d, ds, names, sets)
    if W.LESION in names:
        j = names.index(W.LESION)
        out["lesion"] = {g: {v: [float(r2[x][v]["kernel"][j]) for x in labs(g, r2)] for v in VIEWS} for g in pm}
        out["lesion"]["image"] = {v: float(r2["image"][v]["kernel"][j]) for v in VIEWS}
    return out


def score(path, a):
    import memorisation as MEM
    import own_parts as O
    import shared_measures as SM

    paths = code_paths(a)
    report = {"codes": {g: len(labs(g, paths)) for g in GROUPS}, "evaluations": evaluations(a.logs)}
    print(f"codes {json.dumps(report['codes'])}; evaluation rows "
          f"{json.dumps({k: len(v) for k, v in report['evaluations'].items()})}", flush=True)
    exposure = json.loads(Path(a.exposure).read_text())
    label_map = np.load(a.labels)["labels"]
    interior, cells = E.interior_voxels(f"{a.bank2}/train_flair.npy")
    if interior.shape != label_map.shape:
        raise SystemExit(f"interior map {interior.shape} and labels {label_map.shape} differ")
    pool = E.pooling_exposure(exposure, label_map, interior)
    box = {c: m["exposure"] for c, m in exposure["measures"].items()}
    fossa_codes = {c for c, m in exposure["measures"].items()
                   if any(m["name"].replace("Left", "").replace("Right", "").startswith(f) for f in E.FOSSA)}
    report["fossa_codes"] = sorted(fossa_codes)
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
        r2, boot, r2h, booth = read(reps, rows_tr, rows_he, y, folds, idx, idx_he)
        readable = np.maximum(r2["image"]["T1"]["kernel"], r2["image"]["FLAIR"]["kernel"]) >= W.READABLE
        sets = measure_sets(names, readable, box, pool, fossa_codes)
        key = "whole" if k == 0 else "own"
        report[key] = statistics(r2, boot, names, readable, sets)
        report[key + "_heldout"] = statistics(r2h, booth, names, readable, sets)
        print(f"{key}: {report[key]['readable']} readable; M "
              f"{json.dumps({g: round(m['point'], 4) for g, m in report[key]['M'].items()})}", flush=True)
        Path(path).write_text(json.dumps(report, indent=1))
    report["memorisation"] = memorisation(paths, MEM.N_TRAIN)
    Path(path).write_text(json.dumps(report, indent=1))
    print("SCORE", path, flush=True)


# --- the rules (PC) ------------------------------------------------------------------------------------------------


def verdict_j(d, seeds):
    if seeds < MIN_SEEDS:
        return "not read (fewer than 2 B1 seeds)"
    if d["point"] >= SHIFT and d["lo"] > 0:
        return "the moves cost anatomy"
    if d["point"] <= -SHIFT and d["hi"] < 0:
        return "the moves help"
    if abs(d["point"]) <= LEVEL and d["lo"] >= -LEVEL_INTERVAL and d["hi"] <= LEVEL_INTERVAL:
        return "not the moves"
    return "partly"


def verdict_l(d, seeds):
    if seeds < MIN_SEEDS:
        return "not read (fewer than 2 B2 seeds)"
    if d["point"] >= SHIFT and d["lo"] > 0:
        return "under-trained"
    if d["point"] <= -SHIFT and d["hi"] < 0:
        return "longer training costs anatomy"
    if abs(d["point"]) <= LEVEL and d["lo"] >= -LEVEL_INTERVAL and d["hi"] <= LEVEL_INTERVAL:
        return "trained enough"
    return "unresolved"


def replica(rep, old):
    """The largest |M − stage 185's M| over the reference codes, whole and own parts."""
    gaps = {f"{key} {g}": abs(rep[key]["M"][g]["point"] - old[key]["M"][g]["point"])
            for key in ("whole", "own") for g in REFERENCE}
    return max(gaps.values()) <= REPLICA, gaps


def fmt(s):
    return "n/a" if s is None or "point" not in s else f"{s['point']:+.3f} [{s['lo']:+.3f}, {s['hi']:+.3f}]"


def contrast_line(block, old=None):
    c = block["contrast"]
    parts = [f"Δ (B1 − c64) {fmt(c.get('J'))}", f"ΔL (B2 − c512) {fmt(c.get('L'))}",
             f"D (ae64 − B1) {fmt(c.get('D_b1'))}", f"D (ae512 − B2) {fmt(c.get('D_b2'))}"]
    if old is not None:
        parts.append(f"stage 185's D64 {old['D']['64']['readable']['point']:+.3f}, D512 "
                     f"{old['D']['512']['readable']['point']:+.3f}")
    return "; ".join(parts)


def set_lines(block):
    out = []
    for name, label in (("J", "Δ"), ("L", "ΔL"), ("D_b1", "D (ae64 − B1)"), ("D_b2", "D (ae512 − B2)")):
        s = block["sets"].get(name)
        if s is None:
            continue
        fr, pool, poles = s["fossa_vs_rest"], s["pool"], s["poles"]
        out.append(
            f"       {label}: posterior fossa (n {fr['fossa']['n']}) {fmt(fr['fossa'])} vs rest (n {fr['rest']['n']}) "
            f"{fmt(fr['rest'])}; pooling-exposure top third {fmt(pool['top'])}, bottom {fmt(pool['bottom'])}, "
            f"difference {fmt(pool.get('difference'))}; frontal poles (n {poles['n']}) {fmt(poles)}: "
            + ", ".join(f"{k} {v:+.3f}" for k, v in poles["measures"].items()))
    return out


def evaluation_lines(ev):
    out = []
    for g in LOGGED:
        rows = {s: ev.get(f"{g}_s{s}", []) for s in SEEDS}
        final = "; ".join(
            f"s{s} " + (f"{r[-1]['val']:.3f}/{r[-1]['train']:.3f}/{r[-1]['heldout_loss']:.3f} (step {r[-1]['step']})"
                        if r else "no log rows") for s, r in rows.items())
        gaps = []
        for step in (2000, 10000, 20000):
            g_s = [x["train"] - x["val"] for r in rows.values() for x in r if x["step"] == step]
            if g_s:
                gaps.append(f"{step}: {np.median(g_s):+.3f}")
        out.append(f"       {NAMES.get(g, g)}: final val top-1 / train top-1 / held-out loss {final}; train − val top-1 "
                   f"(seeds' median) " + ", ".join(gaps))
    return out


def memorisation_lines(mem):
    out = []
    for g in MEMORISATION:
        m = mem.get(g, {})
        if "seeds" not in m:
            out.append(f"       {NAMES.get(g, g)}: {m.get('skipped', 'missing')}")
            continue
        rows = m["seeds"]
        per = "; ".join(f"s{s} own {r['own']['train']:.3f} -> {r['own']['new']:.3f} (drop {r['own']['drop']:+.3f}, share "
                        f"{r['memorised_share']:.2f})" for s, r in rows.items())
        med = lambda f: float(np.median([f(r) for r in rows.values()]))  # noqa: E731
        out.append(f"       {NAMES.get(g, g)}: {per}; medians: shared {med(lambda r: r['shared']['train']):.3f} -> "
                   f"{med(lambda r: r['shared']['new']):.3f}, whole {med(lambda r: r['whole']['train']):.3f} -> "
                   f"{med(lambda r: r['whole']['new']):.3f}, cross-seed {med(lambda r: np.mean(r['cross_seed'])):.2f}")
    return out


def rules(path, s185, summary_path=None):
    rep = json.loads(Path(path).read_text())
    old = json.loads(Path(s185).read_text())
    holds, gaps = replica(rep, old)
    v = {"replica": "holds" if holds else "fails"}
    lines = ["== Stage 187: the recipe's moves (rule J) and training length at 512 units (rule L) (2 mm; stage 185's "
             "pipeline)",
             f"   replica of stage 185's M (c64, c512, ae64, ae512; whole and own): {v['replica']} (largest gap "
             f"{max(gaps.values()):.4f}, limit {REPLICA})",
             f"   codes per group: {json.dumps(rep['codes'])}; subjects {rep['subjects']['train']} + "
             f"{rep['subjects']['heldout']}; {rep['measures']} measures"]
    w = rep["whole"]
    if holds:
        v["J"] = verdict_j(w["contrast"]["J"], w["seeds"]["b1"])
        v["L"] = verdict_l(w["contrast"]["L"], w["seeds"]["b2"])
    for rule, (x, y) in (("J", ("b1", "c64")), ("L", ("b2", "c512"))):
        lines.append(f"   {rule}: {NAMES[x]} − stage 150's {y}, whole readable measures: {fmt(w['contrast'].get(rule))} -> "
                     f"{v.get(rule, 'not read (replica fails)')}; M {w['M'][x]['point']:.3f} against "
                     f"{w['M'][y]['point']:.3f}")
    lines.append("   described:")
    for key, label in (("whole", "whole measures"), ("own", "own parts"), ("whole_heldout", "held-out subjects alone"),
                       ("own_heldout", "own parts, held-out subjects alone")):
        b = rep[key]
        lines.append(f"     {label} ({b['readable']} readable): {contrast_line(b, old.get(key) if key in old else None)}")
        lines.append("       M: " + "; ".join(f"{g} {m['point']:.3f}" for g, m in b["M"].items()))
        if key == "whole":
            lines += set_lines(b)
    if "lesion" in w:
        le = w["lesion"]
        lines.append("     ST128SV (T1 | FLAIR, seeds 42/1/2): " + "; ".join(
            f"{g} " + " | ".join("/".join(f"{x:.2f}" for x in le[g][view]) for view in VIEWS)
            for g in ("c64", "b1", "c512", "b2", "ae64", "ae512") if g in le)
            + f"; image {le['image']['T1']:.2f} | {le['image']['FLAIR']:.2f}")
    lines.append("     training logs:")
    lines += evaluation_lines(rep["evaluations"])
    lines.append(f"     memorisation (stage 188's measure, training -> new subjects; its d* {D_STAR_188} was simulated "
                 "for 20-unit codes):")
    lines += memorisation_lines(rep.get("memorisation", {}))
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
    for name in ("exports187", "logs", "exposure", "labels", "exports20", "exports150", "ae_dir157", "ae_wide", "bank2",
                 "anchors", "freesurfer", "manifest"):
        s.add_argument(f"--{name.replace('_', '-')}", dest=name, required=True)
    r = sub.add_parser("rules")
    r.add_argument("score", type=Path)
    r.add_argument("--s185", required=True)
    r.add_argument("--summary")
    a = ap.parse_args()
    if a.cmd == "score":
        a.ae20 = a.ae_dir157  # width.code_paths reads a.ae20
        score(a.out, a)
    else:
        rules(a.score, a.s185, a.summary)


if __name__ == "__main__":
    main()

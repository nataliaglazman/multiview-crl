"""Stage 238 (rules in causal/stage238/NOTES.md, written 16 Dec 14:57 before any code or result): does training the
per-box T1-FLAIR code with code batches (box_infonce_cb.py) change what it reads, and how alike the boxes are?

R238a, per group (MTL, DGM): the code-batch code's T1 view against stage 213's plain code of the same seed, both at
    20,000 steps, under stage 235's corrected readout (core235: honest targets; in each outer fold the box with the best
    training-fold score): d_s with its paired 95% interval (1,000 subject resamples). "more" when d_s >= .035 with the
    interval above zero in at least 2 of 3 seeds, "less" when d_s <= -.035 with the interval below zero in at least 2,
    otherwise "no different". The calls at .02 are described.
R238b, per arm and seed: each box's first shared direction (stage 225's first_direction on the box's two-view codes,
    fitted on the training subjects, held out on validation plus test) for every bank subject. A box's redundancy is
    the cross-fitted R2 of its direction from the other boxes' (ridge, alpha by an inner 5-fold search, outer KFold(5,
    shuffle, seed 238)); the arm's value is the median over boxes, boxes with no shared direction left out and counted.
    m_b = max(.05, twice the largest difference between the plain seeds' medians). "less redundant" when the code-batch
    median is at least m_b below the plain median of the same seed in at least 2 of 3 seeds, "more redundant" when at
    least m_b above it in at least 2, otherwise "no different".
Gates (each stops the job with no verdict):
    G1  the plain codes' original reads reproduce stage 213's published reads within .002 (VENT, MTL, DGM, each seed).
        Added at build, before any result: the boxes' T1 components reproduce stage 213's PCA reads, and the plain codes'
        corrected reads reproduce stage 235's, each within .002.
    G2  each code-batch run finished 20,000 steps with a finite loss, and its exports hold every bank subject, finite.
    G3  at every rebuild after the first, the median spread over boxes is below .80.
Described: VENT; both rules under the original readout; the code-batch codes against stage 218's 160,000-step codes, the
boxes' T1 components and the untrained twins; held-out and training cross-view top-1; the spread at each rebuild; how
often each subject was drawn; R238a at .02.

Reused unchanged: stage 235's score235 (Layout, read_both, family, compare) and core235, stage 225's first_direction,
stage 221's load_export, stage 218's load_view, stage 212's score212 (parcel_names), stage 223's masked_voxels, stage
179's subjects_156 and stage 156's region_adni.

    python score238.py OUT.json --bank BANK --work WORK --parcels PARCELS212.NPZ --plain DIR --cb DIR --plain-runs DIR
        --cb-runs DIR --exports160k DIR --cached213 S213.json --cached235 S235.json
        [--exports156 ... --ae96 ... --ae96-untrained ... --floors ... --stage150 ... --manifest ... --anchors ...
        --freesurfer ...] [--jobs 16] [--subjects-from-bank]
    python score238.py rules OUT.json [--summary TXT]

--plain holds s{seed}_trained.npz (stage 213); --cb holds s{seed}_trained.npz and s{seed}_untrained.npz (this stage);
--exports160k holds s{seed}_160k.npz (stage 218); each runs folder holds s{seed}/log.jsonl. Everything written to
OUT.json is an aggregate over subjects.
"""

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

import core235 as K

STAGE = 238
SEEDS = (42, 1, 2)
GROUPS = ("VENT", "MTL", "DGM")
RULE_GROUPS = ("MTL", "DGM")
DESIGNS = ("original", "corrected")
MARGIN, DESCRIBED_MARGIN = 0.035, 0.02
READ_TOL = 0.002
STEPS, EVERY = 20000, 500
SPREAD_MAX = 0.80
MB_FLOOR = 0.05
RESAMPLE_SEED = OUTER_SEED = 238
ALPHAS = np.logspace(-2, 5, 15)
SET = "GEO256"
SPLITS = ("train", "val", "test")
WORDS_A = {"more": "the code-batch code reads more", "less": "the code-batch code reads less",
           "no different": "no different"}


# --- the rules ------------------------------------------------------------------------------------------------------


def call(d, margin=MARGIN):
    lo, hi = d["interval"]
    if d["gain"] >= margin and lo > 0:
        return "more"
    if d["gain"] <= -margin and hi < 0:
        return "less"
    return "no"


def verdict_a(per_seed, margin=MARGIN):
    """R238a for one group: per_seed maps str(seed) to a comparison (gain, interval) of code-batch minus plain."""
    calls = {str(s): call(per_seed[str(s)], margin) for s in SEEDS}
    v = list(calls.values())
    word = "more" if v.count("more") >= 2 else "less" if v.count("less") >= 2 else "no different"
    return {"verdict": word, "calls": calls, "margin": margin}


def margin_b(plain):
    return max(MB_FLOOR, 2 * max(abs(plain[x] - plain[y]) for x, y in itertools.combinations(sorted(plain), 2)))


def verdict_b(plain, cb):
    """R238b: plain and cb map str(seed) to the arm's median redundancy."""
    m = margin_b(plain)
    diff = {s: cb[s] - plain[s] for s in plain}
    calls = {s: "less" if d <= -m else "more" if d >= m else "no" for s, d in diff.items()}
    v = list(calls.values())
    word = "less redundant" if v.count("less") >= 2 else "more redundant" if v.count("more") >= 2 else "no different"
    return {"verdict": word, "calls": calls, "margin": m, "differences": diff}


# --- R238b's pieces -------------------------------------------------------------------------------------------------


def box_redundancy(x, j, seed=OUTER_SEED):
    """Cross-fitted R2 of column j of x from the other columns: ridge (standardized inputs, alpha by an inner 5-fold
    search), outer KFold(5, shuffle, seed); pooled held-out predictions."""
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import KFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    y, others = x[:, j], np.delete(x, j, axis=1)
    pred = np.empty_like(y)
    for tr, te in KFold(5, shuffle=True, random_state=seed).split(others):
        pred[te] = make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS, cv=5)).fit(others[tr], y[tr]).predict(
            others[te])
    return float(1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def redundancy(path, bank, jobs):
    """One export's boxes: their first shared directions (stage 225), then each box's redundancy and the median."""
    from joblib import Parallel, delayed

    import score221 as S21
    import score225 as S25

    t1, fl, train, held, _ = S21.load_export(path, bank)
    k = t1.shape[1]
    res = Parallel(n_jobs=jobs, backend="loky")(
        delayed(S25.first_direction)(t1[train, b], fl[train, b], t1[held, b], fl[held, b]) for b in range(k))
    boxes = [b for b in range(k) if res[b][0] is not None]
    out = {"boxes": k, "with_direction": len(boxes), "without_direction": k - len(boxes),
           "agreement_median": float(np.median([res[b][1] for b in boxes])) if boxes else None}
    if len(boxes) < 3:
        out["median"] = None
        return out
    x = np.column_stack([res[b][0] for b in boxes])
    r2 = Parallel(n_jobs=jobs, backend="loky")(delayed(box_redundancy)(x, j) for j in range(len(boxes)))
    out.update(median=float(np.median(r2)), quartiles=[float(np.percentile(r2, q)) for q in (25, 75)],
               per_box={str(b): v for b, v in zip(boxes, r2)})
    return out


# --- the runs' logs -------------------------------------------------------------------------------------------------


def run_log(path):
    recs = [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
    return ([r for r in recs if r.get("rebuild")], [r for r in recs if "val_top1" in r],
            [r["draws"] for r in recs if "draws" in r])


def check_cb_run(run):
    """G2 (training) and G3 for one code-batch run: (problem or None, the described record)."""
    run = Path(run)
    if not (run / "DONE").exists() or (run / "DONE").read_text().strip() != str(STEPS):
        return f"{run.name} did not finish {STEPS} steps", None
    try:
        rebuilds, evals, draws = run_log(run / "log.jsonl")
    except (OSError, ValueError) as e:
        return f"{run.name}'s log cannot be read ({e})", None
    if not evals or evals[-1]["step"] != STEPS or not np.isfinite(evals[-1]["train_loss"]):
        return f"{run.name}'s log does not end at step {STEPS} with a finite loss", None
    steps = [r["step"] for r in rebuilds]
    if steps != list(range(1, STEPS + 1, EVERY)):
        return f"{run.name} rebuilt at {len(steps)} steps, not every {EVERY} from step 1", None
    spreads = [r["spread_median"] for r in rebuilds]
    rec = {"spread_median_by_rebuild": spreads, "spread_first": spreads[0], "spread_worst_after_first": max(spreads[1:]),
           "rebuild_seconds": float(sum(r["rebuild_seconds"] for r in rebuilds)),
           "val_top1": evals[-1]["val_top1"], "fit_top1": evals[-1]["fit_top1"], "train_loss": evals[-1]["train_loss"],
           "draws": draws[-1] if draws else None}
    if max(spreads[1:]) >= SPREAD_MAX:
        return f"{run.name}: a rebuild after the first has median spread {max(spreads[1:]):.3f} (G3: below {SPREAD_MAX})", rec
    return None, rec


# --- the job --------------------------------------------------------------------------------------------------------


def score(out, a):
    from joblib import Parallel, delayed

    import region_adni as R
    import score179 as S
    import score212 as SC2
    import score218 as S8
    import score223 as SC
    import score235 as S35

    report = {"stage": STAGE, "part": "adni", "margin": MARGIN, "described_margin": DESCRIBED_MARGIN}
    t_start = time.time()

    def save():
        Path(out).write_text(json.dumps(report, indent=1) + "\n")

    def stop(reason):
        report["stopped"] = reason
        save()
        raise SystemExit(f"stage {STAGE} stops: {reason}")

    def note(text):
        print(f"{text} ({time.time() - t_start:.0f} s)", flush=True)

    cached = {}
    for k in (213, 235):
        cached[k] = json.loads(Path(getattr(a, f"cached{k}")).read_text())
        if "stopped" in cached[k]:
            stop(f"stage {k}'s score.json is a stopped report")

    # G2 (training) and G3 from the code-batch runs' logs; the plain runs' memorisation, described
    runs = {}
    for s in SEEDS:
        problem, rec = check_cb_run(Path(a.cb_runs) / f"s{s}")
        if problem:
            report["runs"] = runs
            stop(problem)
        runs[str(s)] = {"cb": rec}
        try:
            _, evals, _ = run_log(Path(a.plain_runs) / f"s{s}" / "log.jsonl")
            runs[str(s)]["plain"] = {"val_top1": evals[-1]["val_top1"], "fit_top1": evals[-1]["fit_top1"],
                                     "train_loss": evals[-1]["train_loss"]}
        except (OSError, ValueError, IndexError, KeyError):
            runs[str(s)]["plain"] = None
    report["runs"] = runs
    import score221 as S21

    for s in SEEDS:
        for folder, name in ((a.cb, f"s{s}_trained.npz"), (a.cb, f"s{s}_untrained.npz"),
                             (a.plain, f"s{s}_trained.npz"), (a.exports160k, f"s{s}_160k.npz")):
            try:
                S21.load_export(Path(folder) / name, a.bank)
            except (ValueError, OSError, KeyError) as e:
                stop(f"G2: {e}")
    note("G2 and G3 pass: three code-batch runs finished, every export holds every bank subject (finite), and every "
         "rebuild after the first matched people")

    # subjects and targets, as stage 235's pass A
    z, _, _, _ = R.load_work(Path(a.work))
    groups = R.column_groups()
    if a.subjects_from_bank:  # the PC stand-in test only
        subjects, z_re = np.array(list(R.bank_index(a.bank))), z
    else:
        subjects, z_re, _ = S.subjects_156(a)
    if len(subjects) != len(z) or not np.allclose(z_re, z, atol=1e-9):
        stop(f"stage 156's subjects could not be rebuilt ({len(subjects)} against {len(z)} rows)")
    n = len(subjects)
    report["subjects"] = int(n)
    unique = R.unique_parts(z, groups, a.jobs)
    splits = K.outer_splits(n)
    worst = 0.0
    for g in GROUPS:
        others = [j for j in range(z.shape[1]) if j not in groups[g]]
        worst = max(worst, float(np.abs(K.base_oof(z[:, others], z[:, groups[g]], splits)
                                        - unique[:, groups[g]]).max()))
    report["base_check"] = {"max_diff": worst}
    if worst > 1e-9:
        stop(f"the fast base does not reproduce stage 156's own parts (largest difference {worst:.1e})")
    lay = S35.Layout(z, unique, groups, splits)
    save()
    note(f"{n} subjects; honest residuals built")

    parcels = np.load(a.parcels)
    labels, domain = parcels[SET], parcels["domain"].astype(bool)
    named = SC2.parcel_names(SET, labels)
    names = list(named)
    flat = labels[domain]
    where = R.bank_index(a.bank)

    def read_many(tasks):
        res = Parallel(n_jobs=a.jobs, backend="loky", max_nbytes=None)(
            delayed(S35.read_both)(name, tr, rows, lay.targets, lay.u, lay.honest, lay.splits)
            for name, tr, rows in tasks)
        bad = [r["name"] for r in res if not r["finite"]]
        if bad:
            stop(f"not finite: {bad[:5]}")
        return {r["name"]: r for r in res}

    def code_tasks(path, prefix):
        try:
            codes = S8.load_view(path, "t1", a.bank, subjects, where)
        except (ValueError, OSError, KeyError) as e:
            stop(f"G2: {e}")
        if codes.shape[1] != len(names):
            stop(f"{prefix}: {codes.shape[1]} boxes, not {len(names)}")
        return [(f"{prefix}|{c}", None, codes[:, b]) for b, c in enumerate(names)]

    dom = SC.masked_voxels(a.bank, domain, "t1")
    rows = np.stack([dom[where[s][0]][where[s][1]] for s in subjects])
    res = read_many([(f"T1|{c}", dom["train"][:, np.flatnonzero(flat == v)], rows[:, np.flatnonzero(flat == v)])
                     for c, v in named.items()])
    del dom, rows
    sources = {"plain": (Path(a.plain), "s{s}_trained.npz"), "cb": (Path(a.cb), "s{s}_trained.npz"),
               "cb_untrained": (Path(a.cb), "s{s}_untrained.npz"), "160k": (Path(a.exports160k), "s{s}_160k.npz")}
    for s in SEEDS:
        for arm, (folder, pattern) in sources.items():
            res.update(read_many(code_tasks(folder / pattern.format(s=s), f"s{s}_{arm}")))
    note(f"{len(res)} representations read both ways")
    sets = {"T1": [f"T1|{c}" for c in names]}
    for s in SEEDS:
        for arm in sources:
            sets[f"s{s}_{arm}"] = [f"s{s}_{arm}|{c}" for c in names]
    fam = {(tag, d, g): S35.family(lay, members, res, d, g)
           for tag, members in sets.items() for d in DESIGNS for g in GROUPS}
    del res
    report["reads"] = {d: {tag: {g: fam[(tag, d, g)][0] for g in GROUPS} for tag in sets} for d in DESIGNS}
    report["picks"] = {d: {tag: {g: fam[(tag, d, g)][2] for g in GROUPS} for tag in sets} for d in DESIGNS}

    # G1: the published reads
    f213, f235 = cached[213]["families"], cached[235]["reads"]["corrected"]["pass_a"]
    checks = []
    for g in GROUPS:
        checks.append((f"T1 components {g} (stage 213's PCA)", fam[("T1", "original", g)][0],
                       f213["PCA"]["unique"][g]["read"]))
        for s in SEEDS:
            checks.append((f"s{s} plain {g}, original (stage 213)", fam[(f"s{s}_plain", "original", g)][0],
                           f213[f"s{s}_trained_t1"]["unique"][g]["read"]))
            checks.append((f"s{s} plain {g}, corrected (stage 235)", fam[(f"s{s}_plain", "corrected", g)][0],
                           f235[f"s{s}_20k"][g]))
    worst = max(checks, key=lambda c: abs(c[1] - c[2]))
    report["read_check"] = {"reads": len(checks), "max_diff": abs(worst[1] - worst[2]), "worst": worst[0]}
    bad = [(k, x, y) for k, x, y in checks if abs(x - y) > READ_TOL]
    if bad:
        stop(f"G1: the plain reference does not reproduce the published reads: {bad[:3]}")
    save()
    note(f"G1 passes: {len(checks)} published reads reproduced (largest difference {report['read_check']['max_diff']:.1e})")

    # R238a and the described comparisons
    comps = {d: {g: {str(s): S35.compare(lay, fam, f"s{s}_cb", f"s{s}_plain", g, d, RESAMPLE_SEED) for s in SEEDS}
                 for g in GROUPS} for d in DESIGNS}
    report["r238a"] = comps
    report["verdicts_a"] = {d: {g: verdict_a(comps[d][g]) for g in GROUPS} for d in DESIGNS}
    report["verdicts_a_described_margin"] = {d: {g: verdict_a(comps[d][g], DESCRIBED_MARGIN) for g in GROUPS}
                                             for d in DESIGNS}
    described = {}
    for against in ("160k", "T1", "cb_untrained"):
        described[against] = {g: {str(s): S35.compare(lay, fam, f"s{s}_cb", against if against == "T1" else
                                                      f"s{s}_{against}", g, "corrected", RESAMPLE_SEED)
                                   for s in SEEDS} for g in GROUPS}
    report["described"] = described
    save()
    note("R238a read")

    # R238b
    red = {}
    for arm, folder in (("plain", Path(a.plain)), ("cb", Path(a.cb))):
        for s in SEEDS:
            try:
                red[f"{arm}_s{s}"] = redundancy(folder / f"s{s}_trained.npz", a.bank, a.jobs)
            except (ValueError, OSError, KeyError) as e:
                stop(f"G2: {e}")
            note(f"R238b: {arm} s{s} median redundancy {red[f'{arm}_s{s}']['median']}")
    report["redundancy"] = red
    if any(red[f"{arm}_s{s}"]["median"] is None for arm in ("plain", "cb") for s in SEEDS):
        report["verdict_b"] = {"verdict": "unread (fewer than 3 boxes with a shared direction)"}
    else:
        report["verdict_b"] = verdict_b({str(s): red[f"plain_s{s}"]["median"] for s in SEEDS},
                                        {str(s): red[f"cb_s{s}"]["median"] for s in SEEDS})
    report["seconds"] = round(time.time() - t_start)
    save()
    note(f"R238a: MTL {report['verdicts_a']['corrected']['MTL']['verdict']}, DGM "
         f"{report['verdicts_a']['corrected']['DGM']['verdict']}; R238b: {report['verdict_b']['verdict']}")


# --- the summary ----------------------------------------------------------------------------------------------------


def fmt(d):
    return f"{d['gain']:+.3f} [{d['interval'][0]:+.3f}, {d['interval'][1]:+.3f}]"


def rules(path, summary=None):
    rep = json.loads(Path(path).read_text())
    lines = [f"== Stage {STAGE}, ADNI: the per-box code with code batches against stage 213's plain code (20,000 steps)"]
    if "stopped" in rep:
        lines.append(f"STOPPED: {rep['stopped']}")
    if "runs" in rep:
        for s, r in rep["runs"].items():
            cb, pl = r.get("cb"), r.get("plain")
            if cb:
                lines.append(f"-- s{s}: spread first {cb['spread_first']:.3f}, worst after the first "
                             f"{cb['spread_worst_after_first']:.3f}; rebuilds {cb['rebuild_seconds']:.0f} s; top-1 val "
                             f"{cb['val_top1']:.3f} fit {cb['fit_top1']:.3f}"
                             + (f" (plain: val {pl['val_top1']:.3f} fit {pl['fit_top1']:.3f})" if pl else "")
                             + (f"; draws min {cb['draws']['min']} median {cb['draws']['median']:.0f} max "
                                f"{cb['draws']['max']}" if cb.get("draws") else ""))
    if "read_check" in rep:
        rc = rep["read_check"]
        lines.append(f"-- G1: {rc['reads']} published reads reproduced (largest difference {rc['max_diff']:.1e}, "
                     f"{rc['worst']})")
    if "reads" in rep:
        lines.append("-- own-part reads (original -> corrected):" + "".join(f"{g:>20s}" for g in GROUPS))
        for tag in rep["reads"]["original"]:
            lines.append(f"   {tag:16s}" + "".join(f"  {rep['reads']['original'][tag][g]:+.3f} -> "
                                                  f"{rep['reads']['corrected'][tag][g]:+.3f}" for g in GROUPS))
    if "verdicts_a" in rep:
        for d in DESIGNS:
            for g in GROUPS:
                per = rep["r238a"][d][g]
                v, v2 = rep["verdicts_a"][d][g], rep["verdicts_a_described_margin"][d][g]
                tag = "rule R238a" if d == "corrected" and g in RULE_GROUPS else "described"
                lines.append(f"-- {tag} {g} ({d}): " + "; ".join(f"s{s} {fmt(per[s])} {v['calls'][s]}" for s in per)
                             + f" -> {v['verdict']} (at .02: {v2['verdict']})")
        for against, per_g in rep["described"].items():
            for g, per in per_g.items():
                lines.append(f"-- described, code batches minus {against} {g} (corrected): "
                             + "; ".join(f"s{s} {fmt(per[s])}" for s in per))
    if "redundancy" in rep:
        for key, r in rep["redundancy"].items():
            med = "none" if r.get("median") is None else f"{r['median']:.3f} [{r['quartiles'][0]:.3f}, " \
                                                         f"{r['quartiles'][1]:.3f}]"
            lines.append(f"-- R238b {key}: median redundancy {med}; {r['with_direction']} boxes with a shared "
                         f"direction, {r['without_direction']} without")
        vb = rep["verdict_b"]
        if "margin" in vb:
            lines.append(f"-- rule R238b: m_b {vb['margin']:.3f}; code batches minus plain "
                         + "; ".join(f"s{s} {d:+.3f} {vb['calls'][s]}" for s, d in vb["differences"].items())
                         + f" -> {vb['verdict']}")
        else:
            lines.append(f"-- rule R238b: {vb['verdict']}")
    if "verdicts_a" in rep and "verdict_b" in rep:
        va = rep["verdicts_a"]["corrected"]
        lines.append(f"VERDICTS: R238a MTL {va['MTL']['verdict']}, DGM {va['DGM']['verdict']}; "
                     f"R238b {rep['verdict_b']['verdict']}")
    text = "\n".join(lines) + "\n"
    if summary:
        Path(summary).write_text(text)
    print(text, end="")
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "rules":
        p = argparse.ArgumentParser()
        p.add_argument("cmd")
        p.add_argument("path")
        p.add_argument("--summary")
        a = p.parse_args(argv)
        return rules(a.path, a.summary)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out")
    for k in ("bank", "work", "parcels", "plain", "cb", "plain-runs", "cb-runs", "exports160k", "cached213",
              "cached235"):
        p.add_argument(f"--{k}", required=True)
    for k in ("exports156", "ae96", "ae96-untrained", "floors", "stage150", "manifest", "anchors", "freesurfer"):
        p.add_argument(f"--{k}")
    p.add_argument("--jobs", type=int, default=16)
    p.add_argument("--subjects-from-bank", action="store_true", help="PC stand-in test only")
    a = p.parse_args(argv)
    score(a.out, a)
    return 0


if __name__ == "__main__":
    sys.exit(main())

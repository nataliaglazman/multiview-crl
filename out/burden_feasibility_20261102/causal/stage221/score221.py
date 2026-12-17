"""Stage 221 (rules in causal/stage221/NOTES.md, written 15 Dec 13:46 and moved here 13:47, amendment A1 14:47 and its
note, before any result): each box's shared content, its label-free width, and its identified block, from the per-box
T1-FLAIR codes; whether the blocks are the same across seeds (R221); and what they track (named afterwards).

Per box and seed (A1; the paper's procedure, reused unchanged):
  1. the shared part: stage 90 B''s adni_width.unseen_variates (chart_check's standardization and CCA on four fifths
     of the training split; a direction kept when its cross-scan correlation on the held-out val and test subjects
     beats both .5 and a shuffled pairing's 95th percentile);
  2. the width: chart_check's chart at u = 1, 2, ..., 8 in turn (3 restarts, early stopping on the remaining fifth),
     each with chart_check's certificate on the held-out subjects; the first u whose worst-direction 95% bound is at
     most .10 (M5). None up to 8: "wider than 8", the features are the shared variates. One shared direction: width 1;
  3. the block: the chart's code at that width, T1 view, every bank subject.

The codes are stage 218's 160,000-step exports unless either of stage 218's verdicts reads "longer training lowers it",
then stage 216's 80,000-step exports (fixed before stage 218's result).

Reused unchanged: stage 90's adni_width (unseen_variates, set_held), stage 82's chart_check (fit_chart,
rebuild_certificate, encode), stage 156's region_adni (load_work, column_groups, unique_parts, bank_index, GROUPS,
STEP_C_LABELS), stage 179's score179 (subjects_156).

    python score221.py OUT.json --stage218 SCORE218.json --long DIR --fallback DIR --work WORK --bank BANK
        [--features-out DIR] [--exports156 ... --freesurfer ...] [--jobs 16] [--subjects-from-bank]
    python score221.py rules OUT.json [--summary TXT]

Everything in OUT.json is an aggregate; the per-subject blocks (--features-out) stay on the cluster.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

SEEDS = (42, 1, 2)
SPLITS = ("train", "val", "test")
BOUND = 0.10  # M5, stage 84 B's rule
MAX_WIDTH = 8  # the note to A1
RESTARTS = 3  # the note to A1
R221_BOXES = 0.5
R221_SEED_R2 = 0.70
GLOBAL_K = 5
MIN_LABELLED = 100
SEED = 221
ANCHORS = (214, 121, 28)
KR_GRID = {"alpha": [1e-2, 1e-1, 1.0], "gamma": [0.03, 0.1, 0.3, 1.0]}  # gamma divided by the block's width


# --- each box: shared part, width, block (labels never enter) -------------------------------------------------------


def box_width(b, t1_tr, fl_tr, t1_ho, fl_ho, max_width=None, restarts=None):
    """One box of one seed: (summary, block for every bank subject in train-then-held order, or None)."""
    import torch

    import adni_width as W
    import chart_check as C

    max_width = MAX_WIDTH if max_width is None else max_width
    restarts = RESTARTS if restarts is None else restarts
    torch.set_num_threads(1)
    W.set_held(len(t1_tr))
    u_train, u_test, fit, held, info = W.unseen_variates(np.stack([t1_tr, fl_tr]), np.stack([t1_ho, fl_ho]),
                                                         np.random.default_rng(0))
    s = int(info["kept"])
    out = {"box": int(b), "shared": s, "agreement": [round(x, 4) for x in info["unseen_agreement"][:10]],
           "null95": [round(x, 4) for x in info["unseen_null95"][:10]], "bounds": {}}
    if s == 0:
        out["width"], out["width_kind"] = 0, "none"
        return out, None
    width, block = s, np.concatenate([u_train[0], u_test[0]])  # no chart: the shared variates
    out["width_kind"] = "one shared direction" if s == 1 else (
        "shared directions" if s <= max_width else f"wider than {max_width}")
    for u in range(1, min(s, max_width + 1)):
        C.UNITS = u
        fits = [C.fit_chart(u_train, fit, held, r, "cpu") for r in range(restarts)]
        enc, dec, _ = fits[int(np.argmin([f[2] for f in fits]))]
        cert = C.rebuild_certificate(enc, dec, u_test, "cpu")
        out["bounds"][str(u)] = round(cert["worst_upper95"], 4)
        if cert["worst_upper95"] <= BOUND:
            codes_tr, codes_te = C.encode(enc, u_train, "cpu"), C.encode(enc, u_test, "cpu")
            width, block = u, np.concatenate([codes_tr[0], codes_te[0]])
            out["width_kind"] = "chart"
            break
    out["width"] = int(width)
    return out, block.astype(np.float64)


def block_r2(fa, fb, train, held):
    """Kernel ridge (RBF; alpha and gamma by 3-fold search on the training subjects) from block fa to block fb, R2 on
    the held-out subjects averaged over fb's units."""
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.model_selection import GridSearchCV

    def std(x):
        sd = x[train].std(0)
        return (x - x[train].mean(0)) / np.where(sd > 0, sd, 1.0)

    x, y = std(fa), std(fb)
    grid = {"alpha": KR_GRID["alpha"], "gamma": [g / x.shape[1] for g in KR_GRID["gamma"]]}
    m = GridSearchCV(KernelRidge(kernel="rbf"), grid, cv=3).fit(x[train], y[train])
    p = m.predict(x[held]).reshape(len(held), -1)
    yh = y[held].reshape(len(held), -1)
    return float(np.mean(1 - ((yh - p) ** 2).mean(0) / yh.var(0)))


def seed_agreement_box(b, blocks, train, held):
    vals = [block_r2(blocks[s1], blocks[s2], train, held) for s1 in SEEDS for s2 in SEEDS if s1 != s2]
    return b, float(np.mean(vals))


def global_share(blocks, b, train, held):
    """How much of box b's block (mean over its units) the first GLOBAL_K principal components of every OTHER box's
    block predict (least squares, fitted on the training subjects, R2 on the held-out subjects)."""
    def std(x):
        sd = x[train].std(0)
        return (x - x[train].mean(0)) / np.where(sd > 0, sd, 1.0)

    others = np.column_stack([std(v) for k, v in blocks.items() if k != b])
    _, _, vt = np.linalg.svd(others[train], full_matrices=False)
    z = np.column_stack([np.ones(len(others)), others @ vt[:GLOBAL_K].T])
    y = std(blocks[b])
    coef = np.linalg.lstsq(z[train], y[train], rcond=None)[0]
    res = y[held] - z[held] @ coef
    return float(np.mean(1 - (res ** 2).mean(0) / y[held].var(0)))


def _share_one(stacked, lo, hi, train, held):
    """global_share for the box whose standardized block is stacked[:, lo:hi], from every other column of stacked."""
    others = np.delete(stacked, np.s_[lo:hi], axis=1)
    _, _, vt = np.linalg.svd(others[train], full_matrices=False)
    z = np.column_stack([np.ones(len(others)), others @ vt[:GLOBAL_K].T])
    y = stacked[:, lo:hi]
    coef = np.linalg.lstsq(z[train], y[train], rcond=None)[0]
    res = y[held] - z[held] @ coef
    return float(np.mean(1 - (res ** 2).mean(0) / y[held].var(0)))


def global_shares(blocks, train, held, jobs):
    """global_share for every box of one seed, the boxes in parallel (the same computation; one SVD per box)."""
    from joblib import Parallel, delayed

    def std(x):
        sd = x[train].std(0)
        return (x - x[train].mean(0)) / np.where(sd > 0, sd, 1.0)

    keys = sorted(blocks)
    cols = [std(blocks[k]) for k in keys]
    edges = np.cumsum([0] + [c.shape[1] for c in cols])
    stacked = np.column_stack(cols)
    vals = Parallel(n_jobs=jobs, backend="loky")(
        delayed(_share_one)(stacked, int(edges[i]), int(edges[i + 1]), train, held) for i in range(len(keys)))
    return dict(zip(keys, vals))


def verdict(widths, agreement):
    """R221 from each seed's boxes with a shared part and the cross-seed block agreement per box."""
    shares = {str(s): float(np.mean([w > 0 for w in widths[s].values()])) for s in SEEDS}
    med = float(np.median(list(agreement.values()))) if agreement else float("nan")
    a = all(v >= R221_BOXES for v in shares.values())
    b = bool(agreement) and med >= R221_SEED_R2
    return {"share_with_content": shares, "boxes_compared": len(agreement), "median_seed_r2": med, "content": a,
            "same_across_seeds": b,
            "verdict": "the features go to the causal stage" if a and b else "they do not"}


# --- naming (labels only describe) ------------------------------------------------------------------------------------

ST_NAMES = {"ST10CV": "intracranial volume", "ST154SV": "total grey matter", "ST155SV": "supratentorial",
            "ST152SV": "cortical white matter", "ST37SV": "lateral ventricle L", "ST96SV": "lateral ventricle R",
            "ST30SV": "inferior lateral ventricle L", "ST89SV": "inferior lateral ventricle R", "ST127SV": "third ventricle",
            "ST9SV": "fourth ventricle", "ST29SV": "hippocampus L", "ST88SV": "hippocampus R", "ST12SV": "amygdala L",
            "ST71SV": "amygdala R", "ST24CV": "entorhinal volume L", "ST24TA": "entorhinal thickness L",
            "ST83CV": "entorhinal volume R", "ST83TA": "entorhinal thickness R", "ST44CV": "parahippocampal volume L",
            "ST44TA": "parahippocampal thickness L", "ST103CV": "parahippocampal volume R",
            "ST103TA": "parahippocampal thickness R", "ST61SV": "thalamus L", "ST120SV": "thalamus R",
            "ST16SV": "caudate L", "ST75SV": "caudate R", "ST53SV": "putamen L", "ST112SV": "putamen R",
            "ST42SV": "pallidum L", "ST101SV": "pallidum R", "ST128SV": "white matter hypointensities"}


def names_37():
    """Readable names of the 37 columns, in column order (ADNI's FreeSurfer codes in brackets)."""
    import region_adni as R

    out = []
    for g, items in R.GROUPS.items():
        for kind, code in items:
            if kind == "asym":
                out.append(f"{g}: {ST_NAMES.get(code[0], code[0]).rsplit(' ', 1)[0]} asymmetry")
            elif kind == "lobe":
                out.append(f"{g}: {code} thickness")
            else:
                out.append(f"{g}: {ST_NAMES.get(code, code)} ({code})")
    return out


def cv_r2(x, y, folds=5):
    """Cross-validated R2 of y from x (least squares with an intercept), five folds of a fixed shuffle."""
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(y))
    pred = np.zeros(len(y))
    z = np.column_stack([np.ones(len(x)), x])
    for k in range(folds):
        te = order[k::folds]
        tr = np.setdiff1d(order, te)
        coef = np.linalg.lstsq(z[tr], y[tr], rcond=None)[0]
        pred[te] = z[te] @ coef
    return float(1 - ((y - pred) ** 2).mean() / y.var())


def name_block(f, z, unique, base, acq, labels, colnames, labnames):
    """One block (subjects, width) on stage 156's subjects: the cross-validated R2 with which it predicts every measure,
    own part, age, sex and label (on the subjects who have it), and how much of the block the acquisition predicts."""
    def top(r2s, names, k=3):
        order = np.argsort(-np.asarray(r2s))[:k]
        return [[names[i], float(r2s[i])] for i in order]

    r_raw = [cv_r2(f, z[:, j]) for j in range(z.shape[1])]
    r_own = [cv_r2(f, unique[:, j]) for j in range(unique.shape[1])]
    lab = []
    for j, name in enumerate(labnames[:labels.shape[1]]):  # stage 156 keeps one column per label, in this order
        ok = np.isfinite(labels[:, j])
        if ok.sum() >= MIN_LABELLED and labels[ok, j].std() > 0:
            lab.append([name, cv_r2(f[ok], labels[ok, j]), int(ok.sum())])
    lab.sort(key=lambda x: -x[1])
    out = {"own": top(r_own, colnames), "raw": top(r_raw, colnames), "labels": lab[:3]}
    for j, name in enumerate(("age", "male")):
        ok = np.isfinite(base[:, j])
        out[name] = cv_r2(f[ok], base[ok, j]) if ok.sum() >= MIN_LABELLED and base[ok, j].std() > 0 else None
    a = acq[:, acq.std(0) > 0]
    out["acquisition_r2"] = float(np.mean([cv_r2(a, f[:, k]) for k in range(f.shape[1])])) if a.shape[1] else None
    return out, r_own


# --- the job ----------------------------------------------------------------------------------------------------------


def load_export(path, bank):
    """An export's codes for every bank subject in the bank's order: (t1, flair) (subjects, boxes, units), the index
    arrays of the training and held-out subjects, and the ids. ValueError on any mismatch or non-finite code."""
    e = np.load(path)
    t1s, fls, ids = [], [], []
    for split in SPLITS:
        want = np.load(Path(bank) / f"{split}_ids.npy", allow_pickle=True).astype(str)
        if f"{split}_ids" not in e.files or not np.array_equal(e[f"{split}_ids"].astype(str), want):
            raise ValueError(f"{Path(path).name} does not hold the bank's {split} subjects in the bank's order")
        for key, store in ((f"{split}_t1", t1s), (f"{split}_flair", fls)):
            if key not in e.files or len(e[key]) != len(want) or not np.isfinite(e[key]).all():
                raise ValueError(f"{Path(path).name}: {key} is missing, short or not finite")
            store.append(e[key].astype(np.float64))
        ids.append(want)
    n_train = len(ids[0])
    t1, fl = np.concatenate(t1s), np.concatenate(fls)
    return t1, fl, np.arange(n_train), np.arange(n_train, len(t1)), np.concatenate(ids)


def choose(path):
    """The codes the rules fix: 160,000 steps unless either of stage 218's verdicts reads "longer training lowers it"."""
    rep = json.loads(Path(path).read_text())
    if "stopped" in rep:
        raise ValueError(f"stage 218 stopped: {rep['stopped']}")
    verdicts = {k: v["verdict"] for k, v in rep["rules"]["rules"].items()}
    return ("80k" if any(v == "longer training lowers it" for v in verdicts.values()) else "160k"), verdicts


def score(out, a):
    from joblib import Parallel, delayed

    import region_adni as R
    import score179 as S

    report = {"stage": 221, "part": "adni", "bound": BOUND, "max_width": MAX_WIDTH, "restarts": RESTARTS}

    def save():
        Path(out).write_text(json.dumps(report, indent=1) + "\n")

    def stop(reason):
        report["stopped"] = reason
        save()
        raise SystemExit(f"stage 221 stops: {reason}")

    try:
        length, v218 = choose(a.stage218)
    except (ValueError, KeyError, OSError) as e:
        stop(f"stage 218's verdicts cannot be read: {e}")
    report["codes"] = {"length": length, "stage218_verdicts": v218}
    folder, tag = (Path(a.long), "160k") if length == "160k" else (Path(a.fallback), "80k")
    print(f"codes: {tag} steps (stage 218: {v218})", flush=True)

    codes, train, held, ids = {}, None, None, None
    for s in SEEDS:
        try:
            t1, fl, train, held, ids_s = load_export(folder / f"s{s}_{tag}.npz", a.bank)
        except (ValueError, OSError, KeyError) as e:
            stop(str(e))
        ids = ids_s if ids is None else ids
        codes[s] = (t1, fl)
    k = codes[SEEDS[0]][0].shape[1]
    tasks = [(s, b) for s in SEEDS for b in range(k)]
    print(f"charting {len(tasks)} boxes (3 seeds x {k}); widths 1-{MAX_WIDTH}, {RESTARTS} restarts", flush=True)
    res = Parallel(n_jobs=a.jobs, backend="loky", verbose=5)(
        delayed(box_width)(b, codes[s][0][train, b], codes[s][1][train, b], codes[s][0][held, b], codes[s][1][held, b],
                           MAX_WIDTH, RESTARTS) for s, b in tasks)
    del codes
    info, blocks, widths = {s: {} for s in SEEDS}, {s: {} for s in SEEDS}, {s: {} for s in SEEDS}
    for (s, b), (row, block) in zip(tasks, res):
        info[s][b], widths[s][b] = row, row["width"]
        if block is not None:
            blocks[s][b] = block
    del res
    both = [b for b in range(k) if all(b in blocks[s] for s in SEEDS)]
    agree = dict(Parallel(n_jobs=a.jobs, backend="loky")(
        delayed(seed_agreement_box)(b, {s: blocks[s][b] for s in SEEDS}, train, held) for b in both))
    report["r221"] = verdict(widths, agree)
    report["boxes"] = {str(s): {str(b): info[s][b] for b in info[s]} for s in SEEDS}
    report["seed_agreement"] = {str(b): v for b, v in agree.items()}
    report["global_share"] = {str(s): {str(b): v for b, v in global_shares(blocks[s], train, held, min(a.jobs, 16)).items()}
                              for s in SEEDS}
    save()
    print(f"R221: {report['r221']['verdict']} (shares {report['r221']['share_with_content']}, median seed R2 "
          f"{report['r221']['median_seed_r2']:.3f} over {report['r221']['boxes_compared']} boxes)", flush=True)
    if a.features_out:
        d = Path(a.features_out)
        d.mkdir(parents=True, exist_ok=True)
        for s in SEEDS:
            np.savez(d / f"features_s{s}.npz", ids=ids, **{f"box{b:03d}": blocks[s][b] for b in blocks[s]})

    z, _, _, inputs = R.load_work(Path(a.work))
    groups = R.column_groups()
    if a.subjects_from_bank:  # the PC stand-in test only: every bank subject, in split order
        subjects = np.array(list(R.bank_index(a.bank)))
        z_re = z
    else:
        subjects, z_re, _ = S.subjects_156(a)
    if len(subjects) != len(z) or not np.allclose(z_re, z, atol=1e-9):
        stop(f"stage 156's subjects could not be rebuilt ({len(subjects)} against {len(z)} rows)")
    unique = R.unique_parts(z, groups, a.jobs)
    pos = {sid: i for i, sid in enumerate(ids)}
    rows = np.array([pos[sid] for sid in subjects])
    colnames, labnames = names_37(), list(R.STEP_C_LABELS)
    base = np.asarray(inputs["base"], np.float64)
    acq = np.asarray(inputs["acq"], np.float64) if "acq" in inputs.files else np.zeros((len(z), 0))
    labels = np.asarray(inputs["labels"], np.float64)
    if labels.shape[1] != len(labnames):
        report["labels_note"] = f"the work folder holds {labels.shape[1]} label columns, not {len(labnames)}"
    order = [(s, b) for s in SEEDS for b in sorted(blocks[s])]
    named = Parallel(n_jobs=a.jobs, backend="loky")(
        delayed(name_block)(blocks[s][b][rows], z, unique, base, acq, labels, colnames, labnames) for s, b in order)
    naming, best_group = {str(s): {} for s in SEEDS}, {}
    for (s, b), (nm, r_own) in zip(order, named):
        naming[str(s)][str(b)] = nm
        for g, cols in groups.items():
            best_group.setdefault(g, {}).setdefault(b, []).append(float(max(r_own[j] for j in cols)))
    report["naming"] = naming
    report["group_boxes"] = {g: sorted(([str(b), float(np.mean(v)), len(v)] for b, v in per.items()),
                                       key=lambda x: -x[1])[:5] for g, per in best_group.items()}
    report["anchors"] = {str(b): {str(s): naming[str(s)].get(str(b)) for s in SEEDS} for b in ANCHORS}
    report["subjects"] = int(len(subjects))
    save()
    print("named: every block against the measures, their own parts, age, sex, acquisition and the labels", flush=True)


def rules(path, summary=None):
    rep = json.loads(Path(path).read_text())
    if "stopped" in rep:
        text = f"== Stage 221: stopped: {rep['stopped']}\n"
    else:
        r = rep["r221"]
        lines = [f"== Stage 221, ADNI: each box's shared part, label-free width and block from the per-box T1-FLAIR codes "
                 f"({rep['codes']['length']} steps; stage 218: {rep['codes']['stage218_verdicts']}); bound "
                 f"{rep['bound']}, widths 1-{rep['max_width']}, {rep['restarts']} restarts; named on "
                 f"{rep.get('subjects', '?')} subjects"]
        for s in SEEDS:
            rows = list(rep["boxes"][str(s)].values())
            shared = np.array([x["shared"] for x in rows])
            kinds = {}
            for x in rows:
                kinds[x["width_kind"]] = kinds.get(x["width_kind"], 0) + 1
            charted = np.array([x["width"] for x in rows if x["width_kind"] == "chart"])
            lines.append(f"-- s{s}: shared directions median {np.median(shared):.0f} (max {shared.max()}); "
                         f"{np.mean(shared > 0):.0%} of boxes share at least one; kinds {kinds}; charted widths "
                         + (f"median {np.median(charted):.0f}, range {charted.min()}-{charted.max()}"
                            if len(charted) else "none"))
        first = rep["boxes"][str(SEEDS[0])]
        same = [all(rep["boxes"][str(s)][b]["width"] == first[b]["width"] for s in SEEDS) for b in first]
        lines.append(f"-- the same width in all three seeds: {np.mean(same):.0%} of boxes")
        ag = np.array(list(rep["seed_agreement"].values())) if rep["seed_agreement"] else np.array([np.nan])
        lines.append(f"-- blocks across seeds ({r['boxes_compared']} boxes): R2 median {np.median(ag):.3f}, quartiles "
                     f"{np.percentile(ag, 25):.3f}-{np.percentile(ag, 75):.3f}")
        for s in SEEDS:
            g = np.array(list(rep["global_share"][str(s)].values()) or [np.nan])
            lines.append(f"-- s{s} global share of the blocks (five components of the other boxes): median "
                         f"{np.median(g):.2f}, quartiles {np.percentile(g, 25):.2f}-{np.percentile(g, 75):.2f}")
        for b, per in rep["anchors"].items():
            for s, nm in per.items():
                w = rep["boxes"][s][b]
                if nm is None:
                    lines.append(f"-- box {int(b):03d} s{s}: no shared part")
                    continue
                own, raw = nm["own"][0], nm["raw"][0]
                lines.append(f"-- box {int(b):03d} s{s} (width {w['width']}, {w['width_kind']}): best own part "
                             f"{own[0]} R2 {own[1]:.2f}; measure {raw[0]} R2 {raw[1]:.2f}; age "
                             f"{(nm['age'] or 0):.2f}; acquisition {(nm['acquisition_r2'] or 0):.2f}")
        for g, top in rep.get("group_boxes", {}).items():
            lines.append(f"-- {g}: boxes whose block predicts its own parts best: " + ", ".join(
                f"{int(b):03d} (R2 {v:.2f})" for b, v, _ in top))
        lines.append(f"rule R221: (a) content {r['content']} (shares {r['share_with_content']}, need "
                     f"{R221_BOXES:.0%}); (b) the same across seeds {r['same_across_seeds']} (median R2 "
                     f"{r['median_seed_r2']:.3f}, need {R221_SEED_R2}) -> {r['verdict']}")
        text = "\n".join(lines) + "\n"
    if summary:
        Path(summary).write_text(text)
    print(text, end="")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "rules":
        p = argparse.ArgumentParser()
        p.add_argument("cmd")
        p.add_argument("out")
        p.add_argument("--summary")
        a = p.parse_args(argv)
        rules(a.out, a.summary)
        return
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out")
    for k in ("stage218", "long", "fallback", "work", "bank"):
        p.add_argument(f"--{k}", required=True)
    p.add_argument("--features-out")
    for k in ("exports156", "ae96", "ae96-untrained", "floors", "stage150", "manifest", "anchors", "freesurfer"):
        p.add_argument(f"--{k}")
    p.add_argument("--jobs", type=int, default=16)
    p.add_argument("--subjects-from-bank", action="store_true", help="PC stand-in test only")
    a = p.parse_args(argv)
    score(a.out, a)


if __name__ == "__main__":
    main()

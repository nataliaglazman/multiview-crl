"""Stage 235 (rules in causal/stage235/NOTES.md, written before this job ran): stages 212, 213, 218, 223 and 227's own-part
comparisons re-read with targets that do not share the readout's folds.

Every comparison is read twice on the same features, subjects, folds and resamples:
  original   as those stages read it (stage 156's own parts, shared folds; score212's fast readout and choice), which
             must reproduce their published reads, comparisons and verdicts (the gates);
  corrected  core235: the readout fitted on honest residuals (stage 209's design), predicting the same held-out own
             parts; the box chosen on training-fold scores of the honest residuals.

Pass A (the original bank, stage 156's 1,019 subjects): the MT and DG masks' T1 components (stage 212's bar), the 256
boxes' T1 and FLAIR components, the per-box codes' T1 view at 20,000 steps (stage 213) and 160,000 steps (stage 218).
Pass B (stage 227's 1,014 matched subjects): the boxes' T1 (aligned bank), stored FLAIR (old bank) and aligned FLAIR
components, the 160,000-step codes' T1 and FLAIR views.

Reused unchanged: core235 (this stage), stage 156's region_adni and crop_gate, stage 179's score179 (subjects_156),
stage 212's score212 (fast_reads, chosen, read_of, reads_of, parcel_names), stage 223's score223 (masked_voxels) and
stage 218's score218 (load_view).

    python score235.py OUT.json --old-bank OLD --new-bank NEW --work WORK --parcels PARCELS212.NPZ --crops CROPS.npz
        --exports20k DIR --exports160k DIR --cached156 S156.json --cached212 S212.json --cached213 S213.json
        --cached218 S218.json --cached223 S223.json --cached227 S227.json [--strict-margin M]
        [--exports156 ... --ae96 ... --ae96-untrained ... --floors ... --stage150 ... --manifest ... --anchors ...
        --freesurfer ...] [--jobs 16] [--subjects-from-bank]
    python score235.py rules OUT.json [--summary TXT]

DIR (exports20k) holds s{seed}_trained.npz (stage 213's exports); DIR (exports160k) holds s{seed}_160k.npz (stage
218's). Everything written to OUT.json is an aggregate over subjects.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

import core235 as K

STAGE = 235
SEEDS = (42, 1, 2)
READ_GROUPS = ("VENT", "MTL", "DGM")
RULE_GROUPS = ("MTL", "DGM")
KINDS = ("raw", "unique")
SET = "GEO256"
MASKS = (("MT", "MTL"), ("DG", "DGM"))
MASK_OF = {g: c for c, g in MASKS}
CROPS = ("MT", "DG", "V")
DESIGNS = ("original", "corrected")
MARGIN = 0.02  # every rule's margin, as the stages re-read set it (the simulation's check: NOTES.md)
REACH = 0.02  # stage 212: the boxes reach the mask at the mask's read minus this
BASE_TOL = 1e-9  # the fast base against region_adni.unique_parts
MASK_TOL = 0.005  # the masks' original reads against stage 156's score.json (stage 212's check)
READ_TOL = 0.002  # every other original read, gain and interval end against its stage's score.json
RESAMPLE_SEEDS = {"R212": 212, "R213": 213, "D218": 218, "R223": 223, "R227": 223, "shift": 235}
RESAMPLES = 1000
SPLITS = ("train", "val", "test")
FLAIR_VIEW = "FLAIR-view code against the aligned FLAIR read"
CODE_WORDS = {"above": "the learned box codes read more than the box's T1 components", "below": "less",
              "level": "no different", "mixed": "no different"}  # stage 213's words (2 of 3 seeds)
WORDS = {
    "R223a": {"above": "the T1 bar overstates the content bar", "below": "FLAIR reads more", "level": "no different"},
    "R227a": {"above": "alignment raises the FLAIR read", "below": "alignment lowers the FLAIR read",
              "level": "no different"},
    "R227b": {"above": "the T1 bar overstates the content bar", "below": "FLAIR reads more", "level": "no different"},
}


# --- verdicts ------------------------------------------------------------------------------------------------------


def seeds_verdict(calls, words):
    """The call shared by at least 2 of the 3 seeds, in `words` (stages 213, 218, 223b, 227c); else "mixed"."""
    for c in ("above", "below", "level"):
        if sum(v == c for v in calls.values()) >= 2:
            return words.get(c, c)
    return words.get("mixed", "mixed")


def verdicts(comp, margin=MARGIN):
    """Every re-read verdict from one design's comparisons (NOTES.md):
    R212: the boxes reach the mask when they read at least the mask's read minus .02;
    R213, D218: the codes at 20,000 and 160,000 steps against the boxes' T1 components, 2 of 3 seeds;
    R223a, R227a, R227b: one comparison; R223b, R227c: 2 of 3 seeds ("above", "level", "below", else "mixed").
    A call is "above" (at least `margin` more, paired interval above zero), "below" (the mirror) or "level"."""
    out = {}
    for g in RULE_GROUPS:
        d = comp["R212"][g]
        out[f"R212 {g}"] = {"boxes": d["read"], "mask": d["against_read"], "need": d["against_read"] - REACH,
                            "verdict": "reaches the mask" if d["read"] >= d["against_read"] - REACH
                            else "short of the mask"}
        for r in ("R213", "D218"):
            calls = {s: K.call(x["gain"], x["interval"], margin) for s, x in comp[r][g].items()}
            out[f"{r} {g}"] = {"calls": calls, "verdict": seeds_verdict(calls, CODE_WORDS)}
        for r in ("R223a", "R227a", "R227b"):
            c = K.call(comp[r][g]["gain"], comp[r][g]["interval"], margin)
            out[f"{r} {g}"] = {"call": c, "verdict": WORDS[r][c]}
        for r in ("R223b", "R227c"):
            calls = {s: K.call(x["gain"], x["interval"], margin) for s, x in comp[r][g].items()}
            out[f"{r} {g}"] = {"calls": calls, "verdict": seeds_verdict(calls, {})}
    return out


def published(c212, c213, c218, c223, c227, margin=MARGIN):
    """The verdicts as the stages published them, from their score.json: R212 from stage 212's "geo_reaches"; R213,
    R223 and R227 as written; D218 from stage 218's "against PCA" comparisons, read with R213's rule (stage 218
    described them)."""
    out = {}
    for g in RULE_GROUPS:
        out[f"R212 {g}"] = "reaches the mask" if c212["r212"]["groups"][g]["geo_reaches"] else "short of the mask"
        out[f"R213 {g}"] = c213["r213"]["groups"][g]["verdict"]
        calls = {s: K.call(x["gain"], x["interval"], margin) for s, x in c218["comparisons"]["against PCA"][g].items()}
        out[f"D218 {g}"] = seeds_verdict(calls, CODE_WORDS)
        for r in ("R223a", "R223b"):
            out[f"{r} {g}"] = c223["rules"]["rules"][f"{r} {g}"]["verdict"]
        for r in ("R227a", "R227b", "R227c"):
            out[f"{r} {g}"] = c227["rules"]["rules"][f"{r} {g}"]["verdict"]
    return out


def published_comparisons(c213, c218, c223, c227):
    """{(rule, group, seed or ""): {"gain", "interval"}}: every published comparison this stage re-reads."""
    out = {}
    for g in RULE_GROUPS:  # stage 213 compared MTL and DGM only
        for s, x in c213["gains"][g].items():
            out[("R213", g, s)] = x
    for g in READ_GROUPS:
        for s, x in c218["comparisons"]["against PCA"][g].items():
            out[("D218", g, s)] = x
        for r, src in (("R223a", c223), ("R227a", c227), ("R227b", c227)):
            out[(r, g, "")] = src["comparisons"][r][g]
        for r, src in (("R223b", c223), ("R227c", c227), (FLAIR_VIEW, c227)):
            for s, x in src["comparisons"][r][g].items():
                out[(r, g, s)] = x
    return out


def standing(orig, corr):
    """R235 per verdict: "stands" when the corrected design's verdict is the original's, else "changes"."""
    return {k: {"original": orig[k]["verdict"], "corrected": corr[k]["verdict"],
                "outcome": "stands" if orig[k]["verdict"] == corr[k]["verdict"] else "changes"} for k in orig}


def reading(stand):
    changed = [k for k, v in stand.items() if v["outcome"] == "changes"]
    if not changed:
        return "every re-read verdict stands with targets that do not share the readout's folds"
    return "changed with honest targets: " + "; ".join(
        f"{k} ({stand[k]['original']} -> {stand[k]['corrected']})" for k in changed)


# --- reading one representation both ways ----------------------------------------------------------------------------


def read_both(name, train, rows, targets, u, honest, splits):
    """One representation (box or mask voxels -> 64 components, or a code when train is None): the original read of
    every target (score212.fast_reads: raw and own parts, as stages 212-227) and the corrected read of the own parts."""
    import region_adni as R
    import score212 as SC2

    f = R.pcs(train, rows) if train is not None else rows
    out = {"name": name, "finite": bool(np.isfinite(f).all())}
    if out["finite"]:
        _, po, io = SC2.fast_reads(f, targets)
        pc, ic = K.corrected_reads(f, honest, u, splits)
        out.update(original=(po, io), corrected=(pc, ic))
    return out


class Layout:
    """One subject set's targets: stages 212-227's 52 columns (raw and own parts of VENT, MTL, DGM) and their weights
    for the original design; the 26 own-part columns, their honest residuals per outer fold and the training-fold
    weights for the corrected one."""

    def __init__(self, z, unique, groups, splits, honest_u=None, weights_from=None):
        import crop_gate as G

        self.splits = splits
        self.folds = [te for _, te in splits]
        wz, wu = (z, unique) if weights_from is None else weights_from  # stage 227: weights over all 1,019 rows
        targets, cols = [], {}
        for kind, src, wsrc in (("raw", z, wz), ("unique", unique, wu)):
            for g in READ_GROUPS:
                ms = list(range(len(targets), len(targets) + len(groups[g])))
                targets += [src[:, j] for j in groups[g]]
                cols[(kind, g)] = (ms, wsrc[:, groups[g]].var(0))
        self.targets = np.column_stack(targets)
        self.t = np.column_stack([G.standardized(self.targets[:, j].reshape(-1, 1))[:, 0]
                                  for j in range(self.targets.shape[1])])
        self.cols = cols
        # the corrected design's held-out targets: the own parts from bases fitted on the readout's fitting rows
        # (stage 156's own parts when its folds are the readout's, as in pass A)
        u = unique if honest_u is None else honest_u
        self.u = np.column_stack([u[:, groups[g]] for g in READ_GROUPS])
        self.tu = K.standardized_cols(self.u)
        self.ms, j = {}, 0
        for g in READ_GROUPS:
            self.ms[g] = list(range(j, j + len(groups[g])))
            j += len(groups[g])
        self.wu = {g: self.u[:, self.ms[g]].var(0) for g in READ_GROUPS}
        per_group = {}
        for g in READ_GROUPS:
            others = [k for k in range(z.shape[1]) if k not in groups[g]]
            per_group[g] = K.honest_targets(z[:, others], z[:, groups[g]], splits)
        self.honest = [np.column_stack([per_group[g][f] for g in READ_GROUPS]) for f in range(len(splits))]
        self.hw = {g: K.honest_weights(self.honest, self.ms[g]) for g in READ_GROUPS}

    def target(self, design, g):
        """(standardized targets, columns, weights) of group g's own parts under `design`."""
        if design == "original":
            ms, w = self.cols[("unique", g)]
            return self.t, ms, w
        return self.tu, self.ms[g], self.wu[g]


def family(lay, names, results, design, g):
    """A set's read of group g's own parts, with the member chosen on training folds (score212.chosen for the original
    design, core235.chosen for the corrected one; a one-member set is read as it is): (read, predictions, picks)."""
    import score212 as SC2

    t, ms, w = lay.target(design, g)
    preds = {c: results[c][design][0] for c in names}
    inners = {c: results[c][design][1] for c in names}
    if len(names) == 1:
        p, picks = preds[names[0]], list(names)
    elif design == "original":
        p, picks = SC2.chosen(names, preds, inners, lay.folds, ms, w)
    else:
        p, picks = K.chosen(names, preds, inners, lay.splits, ms, lay.hw[g])
    return K.group_read(t, p, ms, w), p, picks


def compare(lay, fam, x, y, g, design, seed):
    """x's read minus y's (group g, one design), with the paired 95% interval over subject resamples."""
    (rx, px, _), (ry, py, _) = fam[(x, design, g)], fam[(y, design, g)]
    t, ms, w = lay.target(design, g)
    return {"x": x, "y": y, "read": rx, "against_read": ry, "gain": rx - ry,
            "interval": K.paired_interval(t, px, py, ms, w, seed, RESAMPLES)}


def change(lay, fam, x, y, g, seed):
    """How far the corrected design moves the gain x - y (group g): its gain minus the original's, with the paired 95%
    interval (the same resampled subjects for both designs and both representations)."""
    ox, oy = fam[(x, "original", g)], fam[(y, "original", g)]
    cx, cy = fam[(x, "corrected", g)], fam[(y, "corrected", g)]
    to, mo, wo = lay.target("original", g)
    tc, mc, wc = lay.target("corrected", g)
    rng = np.random.default_rng(seed)
    n = len(to)
    draws = []
    for _ in range(RESAMPLES):
        idx = rng.integers(0, n, n)
        draws.append(K.group_read(tc, cx[1], mc, wc, idx) - K.group_read(tc, cy[1], mc, wc, idx)
                     - K.group_read(to, ox[1], mo, wo, idx) + K.group_read(to, oy[1], mo, wo, idx))
    return {"x": x, "y": y, "change": (cx[0] - cy[0]) - (ox[0] - oy[0]),
            "interval": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]}


# --- the job --------------------------------------------------------------------------------------------------------


def score(out, a):
    from joblib import Parallel, delayed

    import region_adni as R
    import score179 as S
    import score212 as SC2
    import score218 as S8
    import score223 as SC

    report = {"stage": STAGE, "part": "adni", "designs": list(DESIGNS), "margin": MARGIN,
              "honest_split": {"folds": K.HONEST_K, "seed": K.HONEST_SEED}}
    t_start = time.time()

    def save():
        Path(out).write_text(json.dumps(report, indent=1) + "\n")

    def stop(reason):
        report["stopped"] = reason
        save()
        raise SystemExit(f"stage {STAGE} stops: {reason}")

    def note(text):
        print(f"{text} ({time.time() - t_start:.0f} s)", flush=True)

    def read_many(tasks, lay):
        res = Parallel(n_jobs=a.jobs, backend="loky", max_nbytes=None)(
            delayed(read_both)(name, tr, rows, lay.targets, lay.u, lay.honest, lay.splits) for name, tr, rows in tasks)
        bad = [r["name"] for r in res if not r["finite"]]
        if bad:
            stop(f"not finite: {bad[:5]}")
        return {r["name"]: r for r in res}

    cached = {k: json.loads(Path(getattr(a, f"cached{k}")).read_text()) for k in (156, 212, 213, 218, 223, 227)}
    for k, rep in cached.items():
        if "stopped" in rep:
            stop(f"stage {k}'s score.json is a stopped report")
    try:
        pub = published_comparisons(cached[213], cached[218], cached[223], cached[227])
        then_verdicts = published(cached[212], cached[213], cached[218], cached[223], cached[227])
    except KeyError as e:
        stop(f"a cached report lacks its comparisons or verdicts ({e})")

    # subjects and targets, as stages 212-227
    old_ids = {sp: np.load(Path(a.old_bank) / f"{sp}_ids.npy", allow_pickle=True).astype(str) for sp in SPLITS}
    new_ids = {sp: np.load(Path(a.new_bank) / f"{sp}_ids.npy", allow_pickle=True).astype(str) for sp in SPLITS}
    dropped = set(np.concatenate(list(old_ids.values()))) - set(np.concatenate(list(new_ids.values())))
    for sp in SPLITS:
        if list(new_ids[sp]) != [s for s in old_ids[sp] if s not in dropped]:
            stop(f"the new bank's {sp} ids are not the old bank's minus the dropped, in order")
    a.bank = a.old_bank
    z, _, _, _ = R.load_work(Path(a.work))
    groups = R.column_groups()
    if a.subjects_from_bank:  # the PC stand-in test only
        subjects, z_re = np.array(list(R.bank_index(a.old_bank))), z
    else:
        subjects, z_re, _ = S.subjects_156(a)
    if len(subjects) != len(z) or not np.allclose(z_re, z, atol=1e-9):
        stop(f"stage 156's subjects could not be rebuilt ({len(subjects)} against {len(z)} rows)")
    n = len(subjects)
    report["subjects"] = {"pass_a": int(n)}
    unique = R.unique_parts(z, groups, a.jobs)
    splits = K.outer_splits(n)
    worst = 0.0
    for g in READ_GROUPS:
        others = [k for k in range(z.shape[1]) if k not in groups[g]]
        worst = max(worst, float(np.abs(K.base_oof(z[:, others], z[:, groups[g]], splits)
                                        - unique[:, groups[g]]).max()))
    report["base_check"] = {"max_diff": worst}
    if worst > BASE_TOL:
        stop(f"the fast base does not reproduce stage 156's own parts (largest difference {worst:.1e})")
    report["base_r2"] = {g: [float(1 - x) for x in unique[:, groups[g]].var(0)] for g in READ_GROUPS}
    lay_a = Layout(z, unique, groups, splits)
    save()
    note(f"pass A: {n} subjects; the fast base reproduces stage 156's own parts (largest difference {worst:.1e}); "
         "honest residuals built")

    parcels = np.load(a.parcels)
    labels, domain = parcels[SET], parcels["domain"].astype(bool)
    named = SC2.parcel_names(SET, labels)
    names = list(named)
    flat = labels[domain]
    if set(names) != set(cached[212]["sets"][SET]["reads"]):
        stop(f"the {SET} boxes are not stage 212's ({len(names)} against {len(cached[212]['sets'][SET]['reads'])})")
    where_old, where_new = R.bank_index(a.old_bank), R.bank_index(a.new_bank)
    crops = {c: m.astype(bool) for c, m in np.load(a.crops).items() if c in CROPS}

    def box_tasks(bank, key, where, subj, prefix, train_rows=None):
        dom = SC.masked_voxels(bank, domain, key)
        rows = np.stack([dom[where[s][0]][where[s][1]] for s in subj])
        train = dom["train"] if train_rows is None else dom["train"][train_rows]
        del dom
        return [(f"{prefix}|{c}", train[:, np.flatnonzero(flat == v)], rows[:, np.flatnonzero(flat == v)])
                for c, v in named.items()]

    def code_tasks(path, view, bank, subj, where, prefix):
        try:
            codes = S8.load_view(path, view, bank, subj, where)
        except (ValueError, OSError, KeyError) as e:
            stop(str(e))
        if codes.shape[1] != len(names):
            stop(f"{prefix}: {codes.shape[1]} boxes, not {len(names)}")
        return [(f"{prefix}|{c}", None, codes[:, b]) for b, c in enumerate(names)]

    # pass A: masks, boxes (T1, FLAIR), codes (20,000 and 160,000 steps, T1 view)
    tasks = []
    for c in ("MT", "DG"):
        vox = SC.masked_voxels(a.old_bank, crops[c], "t1")
        tasks.append((f"MASK|{c}", vox["train"], np.stack([vox[where_old[s][0]][where_old[s][1]] for s in subjects])))
    res = read_many(tasks, lay_a)
    for key, prefix in (("t1", "T1"), ("flair", "FLAIR")):
        res.update(read_many(box_tasks(a.old_bank, key, where_old, subjects, prefix), lay_a))
    for s in SEEDS:
        res.update(read_many(code_tasks(Path(a.exports20k) / f"s{s}_trained.npz", "t1", a.old_bank, subjects,
                                        where_old, f"s{s}_20k"), lay_a))
        res.update(read_many(code_tasks(Path(a.exports160k) / f"s{s}_160k.npz", "t1", a.old_bank, subjects,
                                        where_old, f"s{s}_160k"), lay_a))
    note(f"pass A: {len(res)} representations read both ways")
    sets_a = {"MT": ["MASK|MT"], "DG": ["MASK|DG"], "T1": [f"T1|{c}" for c in names],
              "FLAIR": [f"FLAIR|{c}" for c in names]}
    for s in SEEDS:
        for length in ("20k", "160k"):
            sets_a[f"s{s}_{length}"] = [f"s{s}_{length}|{c}" for c in names]
    fam_a = {(tag, d, g): family(lay_a, members, res, d, g)
             for tag, members in sets_a.items() for d in DESIGNS for g in READ_GROUPS}

    # gates: the original design reproduces the published reads
    then = cached[212]["sets"][SET]["reads"]
    worst = max(((c, k, g, abs(SC2.reads_of(lay_a.t, res[f"T1|{c}"]["original"][0], lay_a.cols)[k][g]
                               - then[c][k][g])) for c in names for k in KINDS for g in READ_GROUPS),
                key=lambda x: x[3])
    report["bar_check"] = {"boxes": len(names), "max_diff": worst[3], "worst": f"{worst[0]} {worst[1]} {worst[2]}"}
    if worst[3] > READ_TOL:
        stop(f"the boxes' T1 components do not reproduce stage 212's per-box reads (largest difference "
             f"{worst[3]:.4f}, {report['bar_check']['worst']})")
    del res
    c156 = cached[156]["sets"]["ANAT"]["step_a"]["regions"]
    checks = [(f"mask {c}-{g} (stage 156)", fam_a[(c, "original", g)][0], c156[c]["T1"]["unique"][g], MASK_TOL)
              for c, g in MASKS]
    for g in READ_GROUPS:
        checks.append((f"{SET} T1 {g} (stage 213's PCA)", fam_a[("T1", "original", g)][0],
                       cached[213]["families"]["PCA"]["unique"][g]["read"], READ_TOL))
        checks.append((f"FLAIR {g} (stage 223)", fam_a[("FLAIR", "original", g)][0],
                       cached[223]["families"]["FLAIR"]["unique"][g]["read"], READ_TOL))
        for s in SEEDS:
            checks.append((f"s{s} 20k {g} (stage 213)", fam_a[(f"s{s}_20k", "original", g)][0],
                           cached[213]["families"][f"s{s}_trained_t1"]["unique"][g]["read"], READ_TOL))
            checks.append((f"s{s} 160k {g} (stage 218)", fam_a[(f"s{s}_160k", "original", g)][0],
                           cached[218]["families"][f"s{s}_160k"]["unique"][g]["read"], READ_TOL))
    worst = max(checks, key=lambda c: abs(c[1] - c[2]))
    report["read_check"] = {"pass_a": {"reads": len(checks), "max_diff": abs(worst[1] - worst[2]), "worst": worst[0]}}
    bad = [(k, x, y) for k, x, y, tol in checks if abs(x - y) > tol]
    if bad:
        stop(f"pass A: the original design does not reproduce the published reads: {bad[:3]}")
    save()
    note(f"pass A: the original design reproduces {len(checks)} published reads and stage 212's per-box reads "
         f"(largest differences {abs(worst[1] - worst[2]):.1e} and {report['bar_check']['max_diff']:.1e})")

    # pass B: stage 227's matched subjects
    keep = np.array([s not in dropped for s in subjects])
    subj = subjects[keep]
    nb = len(subj)
    report["subjects"].update(pass_b=int(nb), dropped_among_subjects=int((~keep).sum()), dropped_in_bank=len(dropped))
    splits_b = K.outer_splits(nb)
    zb = z[keep]
    u_b = np.zeros((nb, z.shape[1]))
    for g in READ_GROUPS:
        others = [k for k in range(z.shape[1]) if k not in groups[g]]
        u_b[:, groups[g]] = K.base_oof(zb[:, others], zb[:, groups[g]], splits_b)
    # the original design: stage 227's targets (stage 156's own parts over 1,019 subjects, the matched rows taken); the
    # corrected design: the base refitted inside the readout's own folds over the matched rows
    lay_b = Layout(zb, unique[keep], groups, splits_b, honest_u=u_b, weights_from=(z, unique))
    train_old = np.flatnonzero([s not in dropped for s in old_ids["train"]])
    if not np.array_equal(old_ids["train"][train_old], new_ids["train"]):
        stop("the old bank's training rows do not select the new bank's training subjects")
    res = read_many(box_tasks(a.new_bank, "t1", where_new, subj, "T1"), lay_b)
    res.update(read_many(box_tasks(a.old_bank, "flair", where_old, subj, "FLAIR_stored", train_old), lay_b))
    res.update(read_many(box_tasks(a.new_bank, "flair", where_new, subj, "FLAIR"), lay_b))
    for s in SEEDS:
        for view, suffix in (("t1", ""), ("flair", "_flair")):
            res.update(read_many(code_tasks(Path(a.exports160k) / f"s{s}_160k.npz", view, a.old_bank, subj, where_old,
                                            f"s{s}{suffix}"), lay_b))
    note(f"pass B: {nb} subjects; {len(res)} representations read both ways")
    sets_b = {tag: [f"{tag}|{c}" for c in names] for tag in
              ["T1", "FLAIR_stored", "FLAIR"] + [f"s{s}{x}" for s in SEEDS for x in ("", "_flair")]}
    fam_b = {(tag, d, g): family(lay_b, members, res, d, g)
             for tag, members in sets_b.items() for d in DESIGNS for g in READ_GROUPS}
    del res
    checks = [(f"{tag} {g} (stage 227)", fam_b[(tag, "original", g)][0],
               cached[227]["families"][tag]["unique"][g]["read"]) for tag in sets_b for g in READ_GROUPS]
    worst = max(checks, key=lambda c: abs(c[1] - c[2]))
    report["read_check"]["pass_b"] = {"reads": len(checks), "max_diff": abs(worst[1] - worst[2]), "worst": worst[0]}
    bad = [c for c in checks if abs(c[1] - c[2]) > READ_TOL]
    if bad:
        stop(f"pass B: the original design does not reproduce stage 227's reads: {bad[:3]}")
    save()

    # the comparisons, both designs
    rs = RESAMPLE_SEEDS
    comps = {}
    for d in DESIGNS:
        comps[d] = {
            "R212": {g: compare(lay_a, fam_a, "T1", MASK_OF[g], g, d, rs["R212"]) for g in RULE_GROUPS},
            "R213": {g: {str(s): compare(lay_a, fam_a, f"s{s}_20k", "T1", g, d, rs["R213"]) for s in SEEDS}
                     for g in READ_GROUPS},
            "D218": {g: {str(s): compare(lay_a, fam_a, f"s{s}_160k", "T1", g, d, rs["D218"]) for s in SEEDS}
                     for g in READ_GROUPS},
            "R223a": {g: compare(lay_a, fam_a, "T1", "FLAIR", g, d, rs["R223"]) for g in READ_GROUPS},
            "R223b": {g: {str(s): compare(lay_a, fam_a, f"s{s}_160k", "FLAIR", g, d, rs["R223"]) for s in SEEDS}
                      for g in READ_GROUPS},
            "R227a": {g: compare(lay_b, fam_b, "FLAIR", "FLAIR_stored", g, d, rs["R227"]) for g in READ_GROUPS},
            "R227b": {g: compare(lay_b, fam_b, "T1", "FLAIR", g, d, rs["R227"]) for g in READ_GROUPS},
            "R227c": {g: {str(s): compare(lay_b, fam_b, f"s{s}", "FLAIR", g, d, rs["R227"]) for s in SEEDS}
                      for g in READ_GROUPS},
            FLAIR_VIEW: {g: {str(s): compare(lay_b, fam_b, f"s{s}_flair", "FLAIR", g, d, rs["R227"]) for s in SEEDS}
                         for g in READ_GROUPS}}
    report["comparisons"] = comps
    lays = {"R212": lay_a, "R213": lay_a, "D218": lay_a, "R223a": lay_a, "R223b": lay_a, "R227a": lay_b, "R227b": lay_b,
            "R227c": lay_b, FLAIR_VIEW: lay_b}
    fams = {r: fam_a if lay is lay_a else fam_b for r, lay in lays.items()}
    report["change"] = {
        r: {g: ({s: change(lays[r], fams[r], x["x"], x["y"], g, rs["shift"]) for s, x in per.items()}
                if "gain" not in per else change(lays[r], fams[r], per["x"], per["y"], g, rs["shift"]))
            for g, per in comps["original"][r].items()} for r in comps["original"]}
    report["reads"] = {d: {"pass_a": {tag: {g: fam_a[(tag, d, g)][0] for g in READ_GROUPS} for tag in sets_a},
                           "pass_b": {tag: {g: fam_b[(tag, d, g)][0] for g in READ_GROUPS} for tag in sets_b}}
                       for d in DESIGNS}
    report["picks"] = {d: {"pass_a": {tag: {g: fam_a[(tag, d, g)][2] for g in RULE_GROUPS} for tag in sets_a
                                      if len(sets_a[tag]) > 1},
                           "pass_b": {tag: {g: fam_b[(tag, d, g)][2] for g in RULE_GROUPS} for tag in sets_b}}
                       for d in DESIGNS}

    # gates: the original design reproduces every published comparison and verdict
    diffs = []
    for (r, g, s), x in pub.items():
        mine = comps["original"][r][g][s] if s else comps["original"][r][g]
        diffs.append((f"{r} {g} {s}".strip(), max(abs(mine["gain"] - x["gain"]),
                                                  *(abs(p - q) for p, q in zip(mine["interval"], x["interval"])))))
    worst = max(diffs, key=lambda x: x[1])
    report["comparison_check"] = {"comparisons": len(diffs), "max_diff": worst[1], "worst": worst[0]}
    if worst[1] > READ_TOL:
        stop(f"the original design does not reproduce the published comparisons (largest difference {worst[1]:.4f}, "
             f"{worst[0]})")
    orig, corr = verdicts(comps["original"]), verdicts(comps["corrected"])
    report["verdicts"] = {"original": orig, "corrected": corr}
    mismatch = {k: [orig[k]["verdict"], v] for k, v in then_verdicts.items() if orig[k]["verdict"] != v}
    report["published_check"] = {"verdicts": len(then_verdicts), "mismatch": mismatch}
    if mismatch:
        stop(f"the original design does not recompute the published verdicts: {mismatch}")
    save()
    note(f"the original design reproduces {len(diffs)} published comparisons (largest difference {worst[1]:.1e}) and "
         f"{len(then_verdicts)} published verdicts")

    # described: what the corrected design changes per set (pass A: the same held-out own parts), paired intervals
    shift = {}
    for tag in sets_a:
        shift[tag] = {}
        for g in READ_GROUPS:
            ro, po, _ = fam_a[(tag, "original", g)]
            rc, pc, _ = fam_a[(tag, "corrected", g)]
            to, mo, wo = lay_a.target("original", g)
            tc, mc, wc = lay_a.target("corrected", g)
            rng = np.random.default_rng(rs["shift"])
            draws = []
            for _ in range(RESAMPLES):
                idx = rng.integers(0, n, n)
                draws.append(K.group_read(tc, pc, mc, wc, idx) - K.group_read(to, po, mo, wo, idx))
            shift[tag][g] = {"original": ro, "corrected": rc, "shift": rc - ro,
                             "interval": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]}
    report["shift"] = shift

    report["r235"] = standing(orig, corr)
    report["reading"] = reading(report["r235"])
    if a.strict_margin is not None:  # described: the margin at which the simulation's twins fire at most 5%
        so, sc = verdicts(comps["original"], a.strict_margin), verdicts(comps["corrected"], a.strict_margin)
        report["strict"] = {"margin": a.strict_margin, "standing": standing(so, sc)}
    report["seconds"] = time.time() - t_start
    if "_S_" in json.dumps(report):
        stop("an ID-like string in the report")
    save()
    note(f"stage {STAGE}: {report['reading']}")


# --- the rules (PC) ---------------------------------------------------------------------------------------------------


def rules(path, summary=None):
    rep = json.loads(Path(path).read_text())
    if "stopped" in rep:
        text = f"== Stage {STAGE}: stopped: {rep['stopped']}\n"
    else:
        rc = rep["read_check"]
        lines = [f"== Stage {STAGE}, ADNI: own parts re-read with honest targets (the readout fitted on residuals from "
                 f"bases that never saw the rows it predicts); pass A {rep['subjects']['pass_a']} subjects, pass B "
                 f"{rep['subjects']['pass_b']}",
                 f"-- checks: the fast base reproduces stage 156's own parts ({rep['base_check']['max_diff']:.1e}); the "
                 f"original design reproduces stage 212's per-box reads ({rep['bar_check']['max_diff']:.1e}), "
                 f"{rc['pass_a']['reads']} pass A reads ({rc['pass_a']['max_diff']:.1e}), {rc['pass_b']['reads']} of "
                 f"stage 227's ({rc['pass_b']['max_diff']:.1e}), {rep['comparison_check']['comparisons']} published "
                 f"comparisons ({rep['comparison_check']['max_diff']:.1e}) and "
                 f"{rep['published_check']['verdicts']} published verdicts",
                 "-- base R2 per group (mean over measures): " + ", ".join(
                     f"{g} {np.mean(v):.2f}" for g, v in rep["base_r2"].items())]
        for p in ("pass_a", "pass_b"):
            lines.append(f"-- own-part reads, {p.replace('_', ' ')} (original -> corrected):  "
                         + "  ".join(f"{g:>16s}" for g in READ_GROUPS))
            for tag in rep["reads"]["original"][p]:
                lines.append(f"   {tag:14s}" + "".join(
                    f"  {rep['reads']['original'][p][tag][g]:+.3f} -> {rep['reads']['corrected'][p][tag][g]:+.3f}"
                    for g in READ_GROUPS))
        lines.append("-- corrected minus original, pass A (the same held-out own parts), paired 95% intervals:")
        for tag, per in rep["shift"].items():
            lines.append(f"   {tag:14s}" + "".join(
                f"  {g} {x['shift']:+.3f} [{x['interval'][0]:+.3f}, {x['interval'][1]:+.3f}]" for g, x in per.items()))

        def fmt(x, key="gain"):
            return f"{x[key]:+.3f} [{x['interval'][0]:+.3f}, {x['interval'][1]:+.3f}]"

        for label in rep["comparisons"]["original"]:
            lines.append(f"-- {label} (original | corrected | corrected minus original)")
            for g in rep["comparisons"]["original"][label]:
                o, c = rep["comparisons"]["original"][label][g], rep["comparisons"]["corrected"][label][g]
                m = rep["change"][label][g]
                if "gain" in o:
                    lines.append(f"   {g}: {o['x']} - {o['y']}: {fmt(o)} | {fmt(c)} | {fmt(m, 'change')}")
                else:
                    for s in o:
                        lines.append(f"   {g}: {o[s]['x']} - {o[s]['y']}: {fmt(o[s])} | {fmt(c[s])} | "
                                     f"{fmt(m[s], 'change')}")
        for k, v in rep["r235"].items():
            lines.append(f"rule R235 {k}: original \"{v['original']}\", corrected \"{v['corrected']}\" -> "
                         f"{v['outcome']}")
        if "strict" in rep:
            lines.append(f"-- described, at the strict margin {rep['strict']['margin']:.3f}: " + "; ".join(
                f"{k} {v['original']} -> {v['corrected']}" for k, v in rep["strict"]["standing"].items()))
        lines.append(f"READING: {rep['reading']}")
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
    for k in ("old-bank", "new-bank", "work", "parcels", "crops", "exports20k", "exports160k", "cached156",
              "cached212", "cached213", "cached218", "cached223", "cached227"):
        p.add_argument(f"--{k}", required=True)
    for k in ("exports156", "ae96", "ae96-untrained", "floors", "stage150", "manifest", "anchors", "freesurfer"):
        p.add_argument(f"--{k}")
    p.add_argument("--jobs", type=int, default=16)
    p.add_argument("--strict-margin", type=float, help="described: every verdict also called at this margin")
    p.add_argument("--subjects-from-bank", action="store_true", help="PC stand-in test only")
    a = p.parse_args(argv)
    score(a.out, a)
    return 0


if __name__ == "__main__":
    sys.exit(main())

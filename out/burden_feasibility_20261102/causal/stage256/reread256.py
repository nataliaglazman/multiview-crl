"""Stage 256's re-read with the repaired reader (fixed in causal/stage256/NOTES.md on 17 Dec 23:40, after the first read
and before any read of this stage's codes with a repaired reader): does rule R256's verdict stand under stage 257's W?

Nothing is trained. The first job's kept SimCLR box features and heads give every outer fold's codes again. Seven
representations are ruled (the boxes' T1 components, stage 218's three codes, this stage's three codes) and four are
described (SimCLR's T1 features, the three FLAIR-side codes). Each is read twice on the same people, honest targets and
folds: by O, stage 235's corrected readout with one box per group (the first job's reader), and by W (core257.py: stage
254's reader with gammas up to .3), where each measure takes its box, scaling, gamma and alpha on training folds. A
cross-fitted code is read fold by fold on its own head's codes under both.
R256 then runs unchanged on both: a group is kept when two of the three seeds read at least .03 above stage 218's code of
the same seed and above the T1 components, both paired 95% intervals above zero (1,000 resamples of people, seed 256).
Per group, in stage 257's words:
    grid-limited          (not ruled) W takes its largest gamma or alpha in more than a tenth of the fits of a ruled
                          representation the group uses (core257.at_grid_end, with its amendment A1);
    stands                W gives O's word;
    changes clearly       W gives the other word and, in two of the three seeds, the seed's own pass changed the same way
                          with a shift (the gain under W minus the gain under O, paired over people) clear of zero in the
                          comparison that flipped: a pass lost, any comparison that stopped clearing the margin; a pass
                          gained, every comparison that started to;
    changes at the margin otherwise.
Gates (each stops the job with no reads and no verdict):
    G1  stage 156's people and targets rebuild exactly;
    G3  the two banks hold the same people in the same order and stage 190's alignment check passes; the kept features
        are for the bank's people in its order; every kept head's input means are its own fold's;
    GO  O reproduces the first job's reads of the seven ruled representations within .002 (the kept features are
        half-precision) and gives its verdict again in the same words;
    GW  W held to O's settings equals O within 1e-6 on box 214, for every representation;
    every number is finite.

Reused unchanged: core257 (W, its gains, calls and grid-end test), core254, score257's Family, score256's rule and words,
heads256's Head,
score252's components, stage 235's layout and corrected readout, stages 223, 218, 212, 190, 179 and 156 as in score256.

    python reread256.py OUT.json --bank BANK96 --bank1 BANK192 --work WORK --parcels PARCELS212.NPZ --codes218 DIR
        --kept DIR --cached256 FIRST_SCORE.json [stage 156's other inputs] [--jobs 16]
    python reread256.py rules OUT.json [--summary TXT]

Everything written to OUT.json is an aggregate over people.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

import core235 as K
import core257 as W
import score252 as Z
import score256 as SC
import score257 as S57

STAGE, PART = 256, "adni re-read"
GROUPS, RULE_GROUPS, SEEDS, SPLITS = SC.GROUPS, SC.RULE_GROUPS, SC.SEEDS, SC.SPLITS
MARGIN, NEED, SEED, RESAMPLES = SC.MARGIN, SC.NEED, SC.SEED, 1000
READ_TOL, SAME_TOL, MEAN_TOL = 0.002, 1e-6, 1e-3
SAME_BOX = "GEO256_214"
T1, FEATURES = SC.T1, SC.FEATURES
OWN, CODE, FLAIR = "own s{}", "code s{}", "code s{}, FLAIR"
RULED = (T1, *(OWN.format(s) for s in SEEDS), *(CODE.format(s) for s in SEEDS))
DESCRIBED = (FEATURES, *(FLAIR.format(s) for s in SEEDS))
READERS = ("O", "W")


# --- one box ---------------------------------------------------------------------------------------------------------


def read_set(x, lay, reader):
    """One representation of one box under one reader. `x` is (people, width), or a list with one such array per outer
    fold (a cross-fitted code: fold f is fitted and read on x[f] alone). reader "O": stage 235's corrected readout; "W":
    core257.read; "held": W held to O's settings. Returns (predictions in standardized-target units, inner scores per
    fold and measure, W's settings per fold and measure or None)."""
    cross = isinstance(x, (list, tuple))
    if reader == "O":
        if cross:
            return (*SC.read_cross("", x, lay.honest, lay.u, lay.splits)[SC.DESIGN], None)
        return (*K.corrected_reads(np.asarray(x, np.float64), lay.honest, lay.u, lay.splits), None)
    centres = [h.mean(0) for h in lay.honest]
    centred = [h - c for h, c in zip(lay.honest, centres)]

    def one(features, targets, splits):
        if reader == "held":
            return W.held_to_old(features, targets, splits)
        return W.read(features, {}, targets, splits)[None]

    if cross:
        pred, inner, picks = np.zeros(lay.u.shape), np.zeros((len(lay.splits), lay.u.shape[1])), []
        for f, split in enumerate(lay.splits):
            r = one(np.asarray(x[f], np.float64), [centred[f]], [split])
            pred[split[1]], inner[f] = r["pred"][split[1]], r["inner"][0]
            picks.append(r["picks"][0])
    else:
        r = one(np.asarray(x, np.float64), centred, lay.splits)
        pred, inner, picks = r["pred"].copy(), r["inner"], r["picks"]
    for (_, te), c in zip(lay.splits, centres):
        pred[te] += c
    mu, sd = lay.u.mean(0), lay.u.std(0)
    return (pred - mu) / np.where(sd > 0, sd, 1.0), inner, picks


def read_box(box, sets, lay, reader, same):
    """Every representation of one box under one reader: {"reads": {name: (predictions, inner, settings)}}. `same`: also
    how far W held to O's settings is from O, per representation (gate GW)."""
    out = {"box": box, "reads": {}, "same": {}}
    for name, x in sets.items():
        if not all(bool(np.isfinite(v).all()) for v in (x if isinstance(x, (list, tuple)) else [x])):
            return {"box": box, "bad": f"{name} is not finite"}
        out["reads"][name] = read_set(x, lay, reader)
        if not np.isfinite(out["reads"][name][0]).all():
            return {"box": box, "bad": f"{name}'s predictions are not finite"}
        if same:
            out["same"][name] = float(np.abs(read_set(x, lay, "held")[0] - read_set(x, lay, "O")[0]).max())
    return out


# --- the rule under both readers -------------------------------------------------------------------------------------


def old_read(members, lay, g):
    """O's read of one group from one representation's boxes: the box chosen on training folds, one per group."""
    names = list(members)
    preds, inners = ({c: members[c][i] for c in names} for i in (0, 1))
    p, _ = K.chosen(names, preds, inners, lay.splits, lay.ms[g], lay.hw[g])
    return K.group_read(lay.tu, p, lay.ms[g], lay.wu[g])


def as_old(c, reader):
    return {"gain": c[reader][0], "interval": list(c[reader][1:])}


def under(comp, reader):
    """R256 under one reader: score256.verdict on that reader's gains and intervals."""
    return SC.verdict({s: {g: {k: as_old(c[k][g], reader) for k in ("own", "t1")} for g in RULE_GROUPS}
                       for s, c in comp.items()})


def word(v):
    return f"{'kept' if v['kept'] else 'not kept'} ({v['seeds']} of {len(SEEDS)} seeds)"


def outcome(g, won, comp, ends):
    """One group's outcome, the number of seeds in which the change itself is clear, and each seed's passes and calls.
    A seed counts when its own pass changed the way the verdict did and the shift is clear of zero that way: for a pass
    lost, in any comparison that stopped clearing the margin; for a pass gained, in every comparison that started to. (A
    comparison that moves between "level" and "below" never cleared it, so it is no flip of R256.)"""
    now, was = won["W"][g]["kept"], won["O"][g]["kept"]
    clear, seeds = 0, {}
    for s, c in comp.items():
        pair = [c[k][g] for k in ("own", "t1")]
        o, w = ([W.call(*x[r], MARGIN) == "above" for x in pair] for r in READERS)
        fell = [x["shift"][2] < 0 for x, a, b in zip(pair, o, w) if a and not b]
        rose = [x["shift"][1] > 0 for x, a, b in zip(pair, o, w) if b and not a]
        seeds[s] = {"O": all(o), "W": all(w), "calls": {k: W.moved(x, MARGIN) for k, x in zip(("own", "t1"), pair)}}
        if was and not now:
            clear += int(all(o) and not all(w) and any(fell))
        elif now and not was:
            clear += int(all(w) and not all(o) and all(rose))
    for r in READERS:
        assert sum(v[r] for v in seeds.values()) == won[r][g]["seeds"], (g, r, seeds, won[r][g])
    if any(x is not None and x > W.GRID_END for x in ends.values()):
        return "grid-limited", clear, seeds
    if now == was:
        return "stands", clear, seeds
    return ("changes clearly" if clear >= NEED else "changes at the margin"), clear, seeds


def follows(verdicts, won):
    if verdicts["MTL"]["outcome"] == "grid-limited":
        return "MTL is not ruled until the reader's grid is widened; nothing follows yet"
    tail = " (MTL changed at the margin: the verdict was never firm)" if verdicts["MTL"]["outcome"] == "changes at the margin" else ""
    return SC.follows(won["W"]) + tail


def judge(fam, lay):
    """Comparisons, described comparisons and verdicts from the families' predictions under both readers."""
    def gains(x, y):
        w, o = ((fam[x].pred[r], fam[y].pred[r]) for r in ("W", "O"))
        return {g: W.gains(lay.tu, w, o, lay.ms[g], lay.wu[g], SEED, RESAMPLES) for g in GROUPS}

    comp = {str(s): {"own": gains(CODE.format(s), OWN.format(s)), "t1": gains(CODE.format(s), T1)} for s in SEEDS}
    described = {}
    if all(k in fam for k in DESCRIBED):
        described = {"code minus its input features": {str(s): gains(CODE.format(s), FEATURES) for s in SEEDS},
                     "code, T1 side minus FLAIR side": {str(s): gains(CODE.format(s), FLAIR.format(s)) for s in SEEDS},
                     "SimCLR features minus the T1 components": {"-": gains(FEATURES, T1)}}
    won = {r: under(comp, r) for r in READERS}
    verdicts = {}
    for g in RULE_GROUPS:
        ends = {s: W.at_grid_end(fam[s].settings, fam[s].each["W"], lay.ms[g]) for s in RULED}
        out, clear, seeds = outcome(g, won, comp, ends)
        verdicts[g] = {"O": word(won["O"][g]), "W": word(won["W"][g]), "outcome": out, "clear seeds": clear,
                       "at the grid's end": ends, "seeds": seeds}
    return comp, described, won, verdicts


def families(old, new, lay):
    """{representation: score257.Family} from read_box's outputs under O and under W: O chooses a box per group, W one
    per measure, both on training folds."""
    fam = {}
    for k in old[0]["reads"]:
        o, w = ({r["box"]: r["reads"][k] for r in got} for got in (old, new))
        fam[k] = S57.Family({c: {"O": o[c][:2], "W": w[c][:2], "settings": w[c][2]} for c in o}, lay)
    return fam


def text_of(verdicts):
    return "; ".join(f"{g} {v['W']} under W, {v['O']} under O: {v['outcome']}" for g, v in verdicts.items())


# --- the job ---------------------------------------------------------------------------------------------------------


def mean_gap(features, state, fit):
    """How far a kept head's input means are from the means of the people `fit`, in SDs: the median over scans, boxes
    and channels (half-precision rounding can move a near-constant channel by more than its spread). A head fitted on
    other people is off by about a hundredth of an SD or more; the right one by about a ten-thousandth."""
    return float(np.median(np.abs(features[:, :, fit].mean(2, keepdims=True) - state["mean"].numpy())
                           / (state["sd"].numpy() + 1e-6)))


def codes_of(features, states, row):
    """Each outer fold's codes from the kept features and that fold's kept head: [(2, boxes, scored people, units)]."""
    import torch

    import heads256 as H

    x = torch.from_numpy(features)
    out = []
    for state in states:
        net = H.Head(x.shape[1], x.shape[3], state["w"].shape[-1])
        with torch.no_grad():
            net.w.copy_(state["w"])
        out.append(H.everyones(net, (x - state["mean"]) / (state["sd"] + 1e-6))[:, :, row])
    return out


def score(out, a):
    import torch
    from joblib import Parallel, delayed

    import heads256 as H
    import region_adni as R
    import score179 as S
    import score190 as S90
    import score212 as SC2
    import score218 as S8
    import score223 as SC3
    import score235 as S35

    report = {"stage": STAGE, "part": PART, "margin": MARGIN, "seed": SEED,
              "reader W": {"gammas": list(W.GAMMAS), "alphas": list(W.ALPHAS), "scalings": list(W.SCALINGS)}}
    t_start = time.time()

    def save():
        report["seconds"] = round(time.time() - t_start)
        text = json.dumps(report, indent=1)
        if "_S_" in text:
            Path(out).write_text(json.dumps({"stage": STAGE, "part": PART, "stopped": "an ID-like string in the report"}) + "\n")
            raise SystemExit(f"stage {STAGE} re-read stops: an ID-like string in the report")
        Path(out).write_text(text + "\n")

    def stop(reason):
        for k in ("sets", "comparisons", "described", "verdicts", "verdict", "follows"):
            report.pop(k, None)  # a failed gate leaves no reads and no verdict
        report["stopped"] = reason
        save()
        raise SystemExit(f"stage {STAGE} re-read stops: {reason}")

    def note(text):
        print(f"{text} ({time.time() - t_start:.0f} s)", flush=True)

    first = json.loads(Path(a.cached256).read_text())
    if "stopped" in first:
        stop("the first job's score.json is a stopped report")
    try:
        then = {s: {g: first["reads"][s][g] for g in GROUPS} for s in (*RULED, *DESCRIBED)}
        then_words, then_gains = first["verdict"], first["comparisons"]
    except KeyError as e:
        stop(f"the first job's report lacks a read ({e})")

    # G3: the banks, the boxes and the kept features
    if not S90.same_subjects(a.bank1, a.bank):
        stop("G3: the 1 mm and 2 mm banks do not hold the same people in the same order")
    try:
        offsets = S90.grid_offsets(a.bank1, a.bank)
    except SystemExit as e:
        stop(f"G3: {e}")
    al = S90.alignment(a.bank1, a.bank, offsets)
    report["alignment"] = {v: {"r": min(x["r"]), "best_shifted": max(x["best_shifted"])} for v, x in al.items()}
    if not S90.aligned(al):
        stop("G3: alignment fails: "
             + "; ".join(f"{v} r {min(x['r']):.4f} (best shifted {max(x['best_shifted']):.4f})" for v, x in al.items()))
    parcels = np.load(a.parcels)
    labels, domain = parcels[SC.SET], parcels["domain"].astype(bool)
    if (labels[~domain] >= 0).any() or (labels[domain] < 0).any():
        stop("the boxes do not fill the domain")
    named = SC2.parcel_names(SC.SET, labels)
    boxes = len(named)
    if sorted(named.values()) != list(range(boxes)):
        stop("the boxes are not numbered from 0")
    same_box = SAME_BOX if SAME_BOX in named else list(named)[0]
    if same_box != SAME_BOX and not a.subjects_from_bank:
        stop(f"no box {SAME_BOX}")
    ids = np.concatenate([np.load(Path(a.bank) / f"{sp}_ids.npy", allow_pickle=True).astype(str) for sp in SPLITS])
    kept = np.load(Path(a.kept) / "simclr_box_features.npz")
    if kept["ids"].astype(str).tolist() != ids.tolist():
        stop("G3: the kept features are not for the bank's people in its order")
    x = kept["features"].astype(np.float32)
    if x.ndim != 4 or x.shape[:3] != (2, boxes, len(ids)) or not np.isfinite(x).all():
        stop(f"G3: the kept features have shape {x.shape} or are not finite")
    note(f"G3 passes: alignment r {min(x_['r'] for x_ in report['alignment'].values()):.4f}; {boxes} boxes; kept features "
         f"{x.shape} for the bank's {len(ids)} people")

    # G1: people, targets and the corrected readout's honest targets (as in the first job)
    z, _, _, _ = R.load_work(Path(a.work))
    groups = R.column_groups()
    if a.subjects_from_bank:  # the PC stand-in test only
        people, z_re = np.array(list(R.bank_index(a.bank))), z
    else:
        people, z_re, _ = S.subjects_156(a)
    if len(people) != len(z) or not np.allclose(z_re, z, atol=1e-9):
        stop(f"G1: stage 156's people could not be rebuilt ({len(people)} against {len(z)} rows)")
    n = len(people)
    if n != first["people"]:
        stop(f"G1: {n} people, the first job read {first['people']}")
    unique = R.unique_parts(z, groups, a.jobs)
    splits = K.outer_splits(n)
    worst = 0.0
    for g in GROUPS:
        others = [j for j in range(z.shape[1]) if j not in groups[g]]
        worst = max(worst, float(np.abs(K.base_oof(z[:, others], z[:, groups[g]], splits) - unique[:, groups[g]]).max()))
    report["people"], report["base_check"] = int(n), worst
    if worst > 1e-9:
        stop(f"G1: the fast base does not reproduce stage 156's own parts (largest difference {worst:.1e})")
    lay = S35.Layout(z, unique, groups, splits)
    names = S57.measure_names(groups)
    where = R.bank_index(a.bank)
    sizes = [len(np.load(Path(a.bank) / f"{sp}_ids.npy", allow_pickle=True)) for sp in SPLITS]
    start = dict(zip(SPLITS, np.cumsum([0, *sizes[:-1]])))
    row = np.array([start[where[s][0]] + where[s][1] for s in people])  # each scored person's place in the whole bank
    everyone, n_train = int(sum(sizes)), sizes[0]
    if len(set(row.tolist())) != n:
        stop("G1: a person is scored twice")
    save()
    note(f"G1 passes: {n} people scored, {everyone} in the bank; honest targets built")

    # the representations: T1 components and SimCLR's features (64 components each), stage 218's codes, the heads' codes
    flat, order = labels[domain], list(named.values())
    vox = SC3.masked_voxels(a.bank, domain, "t1")
    scan = np.concatenate([vox[sp] for sp in SPLITS])
    del vox
    train, scored = scan[:n_train], scan[row]
    comps = Parallel(n_jobs=a.jobs, backend="loky", max_nbytes=None)(
        delayed(Z.components)(tr, rows) for b in order
        for tr, rows in ((train[:, flat == b], scored[:, flat == b]), (x[0, b, :n_train], x[0, b, row])))
    held = {T1: dict(zip(order, (c[0] for c in comps[0::2]))),  # as the first job read them; below, all by box number
            FEATURES: dict(zip(order, (c[0] for c in comps[1::2])))}
    del scan, train, scored, comps
    for s in SEEDS:
        try:
            own = S8.load_view(Path(a.codes218) / f"s{s}_160k.npz", "t1", a.bank, people, where)
        except (ValueError, OSError, KeyError) as e:
            stop(f"G3: {e}")
        if own.shape[1] != boxes or own.shape[2] > Z.COMPONENTS:
            stop(f"G3: stage 218's codes have shape {own.shape}")
        held[OWN.format(s)] = {b: own[:, b] for b in order}
    folds = [row[te] for _, te in splits]
    for s in SEEDS:
        states = torch.load(Path(a.kept) / f"heads_s{s}.pt", weights_only=True)
        if len(states) != len(folds):
            stop(f"G3: seed {s} has {len(states)} kept heads for {len(folds)} folds")
        for f, (fold, state) in enumerate(zip(folds, states)):
            # each head's input means are those of its own fold's fitting people (heads256.crossfit's choice), so it never
            # saw the people it is read on
            off = mean_gap(x, state, H.people_of(fold, everyone, s * 100 + f)[0])
            if not off <= MEAN_TOL:
                stop(f"G3: seed {s}'s head {f} was not fitted on its fold's people (input means off by {off:.1e} SD)")
        codes = codes_of(x, states, row)
        for v, tag in ((0, CODE), (1, FLAIR)):
            held[tag.format(s)] = {b: [c[v, b] for c in codes] for b in order}
        del codes
    del x
    note(f"{len(held)} representations of {boxes} boxes are in memory; every kept head's input means are its fold's")

    def tasks():
        for c, b in named.items():
            yield c, {k: v[b] for k, v in held.items()}

    def read_all(reader):
        got = Parallel(n_jobs=a.jobs, backend="loky", max_nbytes=None)(
            delayed(read_box)(c, sets, lay, reader, reader == "W" and c == same_box) for c, sets in tasks())
        bad = [f"{r['box']}: {r['bad']}" for r in got if "bad" in r]
        if bad:
            stop(f"not finite: {bad[0]} ({len(bad)} boxes)")
        return got

    # O first: gate GO costs a few minutes, before W's half hour
    old = read_all("O")
    members = {k: {r["box"]: r["reads"][k] for r in old} for k in held}
    report["old reads"] = {k: {g: [old_read(members[k], lay, g), then[k][g]] for g in GROUPS} for k in held}
    off = {k: max(abs(p - q) for p, q in v.values()) for k, v in report["old reads"].items()}
    report["go"] = {"ruled": max(off[k] for k in RULED), "described": max(off[k] for k in DESCRIBED)}
    worst = max(RULED, key=off.get)
    if not off[worst] <= READ_TOL:
        stop(f"GO: O does not reproduce the first job's reads ({worst}: " + ", ".join(
            f"{g} {p:.4f} against {q:.4f}" for g, (p, q) in report["old reads"][worst].items()) + ")")
    save()
    note(f"GO, reads: O reproduces the first job's {len(RULED)} ruled representations within {report['go']['ruled']:.1e} "
         f"(the described ones within {report['go']['described']:.1e})")

    new = read_all("W")
    same = next(r["same"] for r in new if r["box"] == same_box)
    report["gw"] = {"box": same_box, "sets": len(same), "max_diff": max(same.values())}
    if not report["gw"]["max_diff"] <= SAME_TOL:
        stop(f"GW: W held to O's settings is not O ({max(same, key=same.get)}: {report['gw']['max_diff']:.1e})")
    note(f"GW: W held to O's settings equals O within {report['gw']['max_diff']:.1e} on {same_box} ({len(same)} representations)")
    fam = families(old, new, lay)
    del old, new, members
    comp, described, won, verdicts = judge(fam, lay)
    if SC.words(won["O"]) != then_words:
        stop(f"GO: O gives \"{SC.words(won['O'])}\", the first job gave \"{then_words}\"")
    gap = max(abs(comp[s][k][g]["O"][0] - then_gains[s][g][k]["gain"]) for s in comp for k in ("own", "t1") for g in GROUPS)
    report["go"]["gains"] = gap
    report["sets"] = {k: f.report(lay, names) for k, f in fam.items()}
    report["comparisons"], report["described"], report["verdicts"] = comp, described, verdicts
    report["verdict"], report["follows"] = text_of(verdicts), follows(verdicts, won)
    save()
    note(f"R256 re-read: {report['verdict']}")


# --- the report ------------------------------------------------------------------------------------------------------


def fmt(d):
    return f"{d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]"


def rules(path, summary=None):
    rep = json.loads(Path(path).read_text())
    lines = ["== Stage 256, ADNI, read again: rule R256 under the old reader O and the repaired reader W (core257)"]
    if "alignment" in rep:
        lines.append("-- G3: alignment r " + ", ".join(f"{v} {x['r']:.4f} (best one-voxel shift {x['best_shifted']:.4f})"
                                                       for v, x in rep["alignment"].items()))
    if "go" in rep:
        lines.append(f"-- GO: O reproduces the first job's ruled reads within {rep['go']['ruled']:.1e}, the described ones "
                     f"within {rep['go']['described']:.1e}"
                     + (f", its gains within {rep['go']['gains']:.1e}" if "gains" in rep["go"] else ""))
    if "gw" in rep:
        lines.append(f"-- GW: W held to O's settings equals O within {rep['gw']['max_diff']:.1e} on {rep['gw']['box']} "
                     f"({rep['gw']['sets']} representations)")
    if "stopped" in rep:
        lines.append(f"STOPPED: {rep['stopped']}")
    else:
        lines.append(f"-- {rep['people']} people; own-part reads under O -> W, {'/'.join(GROUPS)} (share of W's fits at its "
                     "grid's end)")
        for s, x in rep["sets"].items():
            lines.append(f"   {s:24s} " + ", ".join(
                f"{x['reads']['O'][g]:.3f} -> {x['reads']['W'][g]:.3f} ("
                + ("not judged" if x["at the grid's end"][g] is None else format(x["at the grid's end"][g], ".2f")) + ")"
                for g in GROUPS))
        for s, x in rep["sets"].items():
            lines.append(f"-- W's settings, {s}: " + "; ".join(
                f"{g} gamma " + "/".join(f"{k} {v:.0%}" for k, v in x["settings"][g]["gammas"].items() if v > 0)
                + f", own scale kept {x['settings'][g]['own scale kept']:.0%}" for g in RULE_GROUPS))
            lines.append(f"-- boxes chosen, {s}: " + "; ".join(
                f"{g} {r} " + ", ".join(f"{c} x{k}" for c, k in list(x["boxes"][r][g].items())[:4]) for g in RULE_GROUPS
                for r in READERS))
        lines.append("-- gains: under W; under O; the shift (W minus O)")
        for g in (*RULE_GROUPS, "VENT"):
            for s, c in rep["comparisons"].items():
                head = "rule R256" if g in RULE_GROUPS else "described"
                for k, other in (("own", "stage 218's code"), ("t1", "the T1 components")):
                    lines.append(f"   {head}, {g} seed {s}, code minus {other}: {fmt(c[k][g]['W'])}; {fmt(c[k][g]['O'])}; "
                                 f"{fmt(c[k][g]['shift'])}")
        for title, per in rep["described"].items():
            for g in GROUPS:
                lines.append(f"   described, {title}, {g}: " + " | ".join(
                    f"{'s' + s + ' ' if s != '-' else ''}{fmt(c[g]['W'])}; {fmt(c[g]['O'])}" for s, c in per.items()))
        for g, v in rep["verdicts"].items():
            ends = ", ".join(f"{s} {'not judged' if x is None else format(x, '.2f')}" for s, x in v["at the grid's end"].items())
            lines.append(f"rule R256 {g}: {v['outcome'].upper()}: O \"{v['O']}\", W \"{v['W']}\"; seeds with a clear change "
                         f"{v['clear seeds']}; at the grid's end: {ends}")
        lines.append(f"VERDICT R256 read again (margin {rep['margin']:g}): {rep['verdict']}; what follows: {rep['follows']}")
    text = "\n".join(lines)
    print(text)
    if summary:
        Path(summary).write_text(text + "\n")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "rules":
        p = argparse.ArgumentParser()
        p.add_argument("cmd")
        p.add_argument("path")
        p.add_argument("--summary")
        a = p.parse_args(argv)
        rules(a.path, a.summary)
        return
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out")
    for k in ("bank", "bank1", "work", "parcels", "codes218", "kept", "cached256"):
        p.add_argument(f"--{k}", required=True)
    for k in ("exports156", "ae96", "ae96-untrained", "floors", "stage150", "manifest", "anchors", "freesurfer"):
        p.add_argument(f"--{k}")
    p.add_argument("--jobs", type=int, default=16)
    p.add_argument("--subjects-from-bank", action="store_true", help="PC stand-in test only")
    a = p.parse_args(argv)
    score(a.out, a)


if __name__ == "__main__":
    main()

"""Stage 256's width control (rules in causal/stage256/NOTES.md, written 18 Dec 11:00 before this code and before any read
of the 32 components, or of the untrained heads with W): under the repaired reader W the two-view code (32 units) reads
MTL .044 to .049 below its input features, which are read on 64 components. Is that the two-view training's doing, or
would any 32-unit summary lose it?

Nothing is trained. From the first job's kept SimCLR box features and heads, eight representations of the 256 boxes are
read by O (stage 235's corrected readout, one box per group) and by W (core257, a box per measure), on the people, honest
targets and folds of the re-read (reread256.py):
    the 64               the features' 64 components (score252.components), as read so far;
    the 32               the leading 32 of those 64;
    code s42, s1, s2     the T1-side code, each outer fold on its own head's codes;
    untrained head s..   the first job's random maps to 32 units, before any training (heads256.untrained).
Rule R256b, under W, for MTL and DGM (paired 95% intervals from 1,000 resamples of people, seed 256; "below": at least .03
lower with the interval below zero):
    no shortfall     (amendment A1, before any run) the code reads below the 64 in fewer than two of the three seeds, so
                     there is nothing to attribute; on ADNI the re-read found the shortfall in every seed of both groups;
    the training's   in at least two of the three seeds the code reads below the 32;
    the width's      otherwise, if the 32 read below the 64;
    not separated    otherwise;
    grid-limited     (not ruled) W takes its largest gamma or alpha in more than a tenth of the fits of the 64, the 32 or a
                     code (core257.at_grid_end).
Gates (each stops the job with no reads and no verdict):
    G1, G3  as reread256.py's, with its check that every kept head's input means are its own fold's;
    GW      checked first: W held to O's settings equals O within 1e-6 on box 214, for all eight representations;
    GR      O and W give the re-read's reads of the 64 and of the three codes again, within .002;
    GU      O gives the first job's reads of the three untrained heads again, within .002 (they are rebuilt on CPU from
            the kept half-precision features);
    every number is finite.

Reused unchanged: reread256's readers, families and checks of the kept heads; core257 (W, its gains, calls and grid-end
test), core254 and score257's Family in the versions the re-read ran with; score256, heads256, score252's components;
stage 235's layout and corrected readout; stages 212, 190, 179 and 156 as in reread256.

    python width256.py OUT.json --bank BANK96 --bank1 BANK192 --work WORK --parcels PARCELS212.NPZ --kept DIR
        --cached256 FIRST_SCORE.json --reread REREAD_SCORE.json [stage 156's other inputs] [--jobs 16]
    python width256.py rules OUT.json [--summary TXT]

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
import reread256 as RR
import score252 as Z
import score256 as SC
import score257 as S57

STAGE, PART = 256, "adni width control"
GROUPS, RULE_GROUPS, SEEDS, SPLITS = SC.GROUPS, SC.RULE_GROUPS, SC.SEEDS, SC.SPLITS
MARGIN, NEED, SEED, RESAMPLES = SC.MARGIN, SC.NEED, SC.SEED, 1000
READ_TOL, SAME_TOL, MEAN_TOL, SAME_BOX = RR.READ_TOL, RR.SAME_TOL, RR.MEAN_TOL, RR.SAME_BOX
NARROW = 32  # the code's width
WIDE, SLIM = SC.FEATURES, f"{SC.FEATURES}, {NARROW} components"
CODE, START = RR.CODE, "untrained head s{}"
CODES, STARTS = tuple(CODE.format(s) for s in SEEDS), tuple(START.format(s) for s in SEEDS)
RULED = (WIDE, SLIM, *CODES)  # what R256b reads; only these can make a group grid-limited
REPEATED = (WIDE, *CODES)  # read by the re-read too (gate GR)
READERS = RR.READERS
A, B, TOTAL = "code minus the 32", "the 32 minus the 64", "code minus the 64"
FOLLOWS = {
    "the training's": "two-view training on these features drops anatomy that 32 plain components keep; this session does "
                      "not propose training SimCLR itself with this loss; a code that also keeps what one scan alone "
                      "shows would need its own rules",
    "the width's": "32 units are too few for these features; a wider head (64 units, heads only) can be proposed, with "
                   "its own rules; the shortfall is not charged to the two-view training",
    "not separated": "the line stays \"the code reads .045 below its features, not attributed\"; nothing new is proposed",
    "no shortfall": "the code does not read below its features here, so there is nothing to attribute; nothing new is proposed",
    "grid-limited": "MTL is not ruled until the reader's grid is widened; nothing follows yet",
}


# --- the rule ---------------------------------------------------------------------------------------------------------


def outcome(narrow, width, total, ends):
    """R256b for one group, under W. narrow: {seed: the gains of the code minus the 32}; width: the gains of the 32 minus
    the 64; total: {seed: the gains of the code minus the 64}; ends: {representation: the share of W's fits at its grid's
    end, or None (not judged)}. Returns (the word, the number of seeds in which the code reads below the 32, each seed's
    call, the call of the 32 against the 64, the number of seeds in which the code reads below the 64)."""
    calls = {s: W.call(*c["W"], MARGIN) for s, c in narrow.items()}
    below = sum(v == "below" for v in calls.values())
    short = sum(W.call(*c["W"], MARGIN) == "below" for c in total.values())
    wide = W.call(*width["W"], MARGIN)
    if any(x is not None and x > W.GRID_END for x in ends.values()):
        word = "grid-limited"
    elif short < NEED:
        word = "no shortfall"
    elif below >= NEED:
        word = "the training's"
    else:
        word = "the width's" if wide == "below" else "not separated"
    return word, below, calls, wide, short


def follows(verdicts):
    return FOLLOWS[verdicts["MTL"]["outcome"]] + "; R256's verdict and what follows from it do not change; the user decides"


def judge(fam, lay):
    """The rule's comparisons, the described ones and each group's verdict, from the families' predictions."""
    def gains(x, y):
        w, o = ((fam[x].pred[r], fam[y].pred[r]) for r in ("W", "O"))
        return {g: W.gains(lay.tu, w, o, lay.ms[g], lay.wu[g], SEED, RESAMPLES) for g in GROUPS}

    comp = {A: {str(s): gains(CODE.format(s), SLIM) for s in SEEDS}, B: {"-": gains(SLIM, WIDE)},
            TOTAL: {str(s): gains(CODE.format(s), WIDE) for s in SEEDS}}
    described = {"code minus the untrained head": {str(s): gains(CODE.format(s), START.format(s)) for s in SEEDS},
                 "untrained head minus the 32": {str(s): gains(START.format(s), SLIM) for s in SEEDS}}
    verdicts = {}
    for g in RULE_GROUPS:
        ends = {s: W.at_grid_end(fam[s].settings, fam[s].each["W"], lay.ms[g]) for s in RULED}
        word, below, calls, wide, short = outcome({s: c[g] for s, c in comp[A].items()}, comp[B]["-"][g],
                                                  {s: c[g] for s, c in comp[TOTAL].items()}, ends)
        verdicts[g] = {"outcome": word, "seeds short": short, "seeds below": below, "calls": calls, "width": wide,
                       "at the grid's end": ends}
    return comp, described, verdicts


def text_of(verdicts):
    return "; ".join(f"{g}: {v['outcome']} (the code reads below the 64 in {v['seeds short']} of {len(SEEDS)} seeds and below "
                     f"the 32 in {v['seeds below']}; the 32 against the 64: {v['width']})" for g, v in verdicts.items())


# --- the job ---------------------------------------------------------------------------------------------------------


def score(out, a):
    import torch
    from joblib import Parallel, delayed

    import heads256 as H
    import region_adni as R
    import score179 as S
    import score190 as S90
    import score212 as SC2
    import score235 as S35

    report = {"stage": STAGE, "part": PART, "margin": MARGIN, "seed": SEED, "narrow": NARROW,
              "reader W": {"gammas": list(W.GAMMAS), "alphas": list(W.ALPHAS), "scalings": list(W.SCALINGS)}}
    t_start = time.time()

    def save():
        report["seconds"] = round(time.time() - t_start)
        text = json.dumps(report, indent=1)
        if "_S_" in text:
            Path(out).write_text(json.dumps({"stage": STAGE, "part": PART, "stopped": "an ID-like string in the report"}) + "\n")
            raise SystemExit(f"stage {STAGE} width control stops: an ID-like string in the report")
        Path(out).write_text(text + "\n")

    def stop(reason):
        for k in ("sets", "comparisons", "described", "verdicts", "verdict", "follows"):
            report.pop(k, None)  # a failed gate leaves no reads and no verdict
        report["stopped"] = reason
        save()
        raise SystemExit(f"stage {STAGE} width control stops: {reason}")

    def note(text):
        print(f"{text} ({time.time() - t_start:.0f} s)", flush=True)

    first, again = (json.loads(Path(p).read_text()) for p in (a.cached256, a.reread))
    if "stopped" in first or "stopped" in again:
        stop("the first job's or the re-read's score.json is a stopped report")
    try:
        then = {s: {r: {g: again["sets"][s]["reads"][r][g] for g in GROUPS} for r in READERS} for s in REPEATED}
        then_gains = {s: {g: again["described"]["code minus its input features"][str(s)][g] for g in GROUPS} for s in SEEDS}
        start = {s: {g: first["reads"][s][g] for g in GROUPS} for s in STARTS}
    except KeyError as e:
        stop(f"an earlier report lacks a read ({e})")

    # G3: the banks, the boxes and the kept features (as reread256.py)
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
    if x.shape[3] <= Z.COMPONENTS:
        stop(f"G3: the kept features have {x.shape[3]} channels; the 64 would not be components")
    note(f"G3 passes: alignment r {min(x_['r'] for x_ in report['alignment'].values()):.4f}; {boxes} boxes; kept features "
         f"{x.shape} for the bank's {len(ids)} people")

    # G1: people, targets and the corrected readout's honest targets (as the first job and the re-read)
    z, _, _, _ = R.load_work(Path(a.work))
    groups = R.column_groups()
    if a.subjects_from_bank:  # the PC stand-in test only
        people, z_re = np.array(list(R.bank_index(a.bank))), z
    else:
        people, z_re, _ = S.subjects_156(a)
    if len(people) != len(z) or not np.allclose(z_re, z, atol=1e-9):
        stop(f"G1: stage 156's people could not be rebuilt ({len(people)} against {len(z)} rows)")
    n = len(people)
    if n != first["people"] or n != again["people"]:
        stop(f"G1: {n} people, the first job read {first['people']} and the re-read {again['people']}")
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
    begin = dict(zip(SPLITS, np.cumsum([0, *sizes[:-1]])))
    row = np.array([begin[where[s][0]] + where[s][1] for s in people])  # each scored person's place in the whole bank
    everyone, n_train = int(sum(sizes)), sizes[0]
    if len(set(row.tolist())) != n:
        stop("G1: a person is scored twice")
    save()
    note(f"G1 passes: {n} people scored, {everyone} in the bank; honest targets built")

    # the representations: the 64 as the first job and the re-read made them, their leading 32, the kept heads' codes
    # (T1 side), and the first job's untrained heads again
    order = list(named.values())
    comps = Parallel(n_jobs=a.jobs, backend="loky", max_nbytes=None)(
        delayed(Z.components)(x[0, b, :n_train], x[0, b, row]) for b in order)
    held = {WIDE: dict(zip(order, (c[0] for c in comps)))}
    del comps
    if any(v.shape != (n, Z.COMPONENTS) for v in held[WIDE].values()):
        stop("the 64 are not 64 components for every box")
    held[SLIM] = {b: v[:, :NARROW] for b, v in held[WIDE].items()}  # score252.components orders them by variance
    folds = [row[te] for _, te in splits]
    for s in SEEDS:
        states = torch.load(Path(a.kept) / f"heads_s{s}.pt", weights_only=True)
        if len(states) != len(folds):
            stop(f"G3: seed {s} has {len(states)} kept heads for {len(folds)} folds")
        for f, (fold, state) in enumerate(zip(folds, states)):
            off = RR.mean_gap(x, state, H.people_of(fold, everyone, s * 100 + f)[0])
            if not off <= MEAN_TOL:
                stop(f"G3: seed {s}'s head {f} was not fitted on its fold's people (input means off by {off:.1e} SD)")
            if state["w"].shape[-1] != NARROW:
                stop(f"G3: seed {s}'s head {f} has {state['w'].shape[-1]} units")
        codes = RR.codes_of(x, states, row)
        held[CODE.format(s)] = {b: [c[0, b] for c in codes] for b in order}
        del codes
    t = torch.from_numpy(x)
    for s in SEEDS:  # as score256.py made them: seed s, standardized on the bank's training people; here on the CPU
        codes = H.untrained(t, np.arange(n_train), s, "cpu")
        if codes.shape[-1] != NARROW:
            stop(f"an untrained head has {codes.shape[-1]} units")
        held[START.format(s)] = {b: codes[0, b, row].astype(np.float64) for b in order}
        del codes
    del x, t
    note(f"{len(held)} representations of {boxes} boxes are in memory; every kept head's input means are its fold's")

    def sets_of(b):
        return {k: v[b] for k, v in held.items()}

    # GW first, on one box: a failure costs a minute, not the passes
    pre = RR.read_box(same_box, sets_of(named[same_box]), lay, "W", True)
    if "bad" in pre:
        stop(f"not finite: {same_box}: {pre['bad']}")
    report["gw"] = {"box": same_box, "sets": len(pre["same"]), "max_diff": max(pre["same"].values()), "each": pre["same"]}
    if not report["gw"]["max_diff"] <= SAME_TOL:
        stop(f"GW: W held to O's settings is not O ({max(pre['same'], key=pre['same'].get)}: {report['gw']['max_diff']:.1e})")
    del pre
    save()
    note(f"GW: W held to O's settings equals O within {report['gw']['max_diff']:.1e} on {same_box} "
         f"({report['gw']['sets']} representations)")

    def read_all(reader):
        got = Parallel(n_jobs=a.jobs, backend="loky", max_nbytes=None)(
            delayed(RR.read_box)(c, sets_of(b), lay, reader, False) for c, b in named.items())
        bad = [f"{r['box']}: {r['bad']}" for r in got if "bad" in r]
        if bad:
            stop(f"not finite: {bad[0]} ({len(bad)} boxes)")
        return got

    # O first: gates GR (O's part) and GU, before W's longer pass
    old = read_all("O")
    members = {k: {r["box"]: r["reads"][k] for r in old} for k in held}
    now = {k: {g: RR.old_read(members[k], lay, g) for g in GROUPS} for k in held}
    del members
    report["old reads"] = {**{k: {g: [now[k][g], then[k]["O"][g]] for g in GROUPS} for k in REPEATED},
                           **{k: {g: [now[k][g], start[k][g]] for g in GROUPS} for k in STARTS}}
    off = {k: max(abs(p - q) for p, q in v.values()) for k, v in report["old reads"].items()}
    report["gr"], report["gu"] = {"O": max(off[k] for k in REPEATED)}, max(off[k] for k in STARTS)
    for gate, which, whose in (("GR", REPEATED, "the re-read's"), ("GU", STARTS, "the first job's")):
        worst = max(which, key=off.get)
        if not off[worst] <= READ_TOL:
            stop(f"{gate}: O does not reproduce {whose} reads ({worst}: " + ", ".join(
                f"{g} {p:.4f} against {q:.4f}" for g, (p, q) in report["old reads"][worst].items()) + ")")
    save()
    note(f"GR, O: the re-read's reads of the 64 and the codes again within {report['gr']['O']:.1e}; GU: the first job's "
         f"untrained heads within {report['gu']:.1e}")

    new = read_all("W")
    fam = RR.families(old, new, lay)
    del old, new
    report["new reads"] = {k: {g: [fam[k].read(lay, "W", g), then[k]["W"][g]] for g in GROUPS} for k in REPEATED}
    off = {k: max(abs(p - q) for p, q in v.values()) for k, v in report["new reads"].items()}
    report["gr"]["W"] = max(off.values())
    worst = max(off, key=off.get)
    if not off[worst] <= READ_TOL:
        stop(f"GR: W does not reproduce the re-read's reads ({worst}: " + ", ".join(
            f"{g} {p:.4f} against {q:.4f}" for g, (p, q) in report["new reads"][worst].items()) + ")")
    for k in held:  # O's read by the families is the read the gates compared
        if max(abs(fam[k].read(lay, "O", g) - now[k][g]) for g in GROUPS) > 1e-9:
            stop(f"{k}: the families' O read is not the gate's")
    comp, described, verdicts = judge(fam, lay)
    report["gr"]["gains"] = max(abs(comp[TOTAL][str(s)][g][r][0] - then_gains[s][g][r][0])
                                for s in SEEDS for g in GROUPS for r in READERS)
    if not report["gr"]["gains"] <= READ_TOL:
        stop(f"GR: the code minus the 64 is not the re-read's (largest difference {report['gr']['gains']:.1e})")
    report["sets"] = {k: f.report(lay, names) for k, f in fam.items()}
    report["comparisons"], report["described"], report["verdicts"] = comp, described, verdicts
    report["verdict"], report["follows"] = text_of(verdicts), follows(verdicts)
    save()
    note(f"R256b: {report['verdict']}")


# --- the report ------------------------------------------------------------------------------------------------------


def rules(path, summary=None):
    rep = json.loads(Path(path).read_text())
    fmt = RR.fmt
    lines = ["== Stage 256, ADNI, width control: is the code's shortfall against its features the two-view training's or "
             "the width's? (rule R256b, under the repaired reader W)"]
    if "alignment" in rep:
        lines.append("-- G3: alignment r " + ", ".join(f"{v} {x['r']:.4f} (best one-voxel shift {x['best_shifted']:.4f})"
                                                       for v, x in rep["alignment"].items()))
    if "gw" in rep:
        lines.append(f"-- GW: W held to O's settings equals O within {rep['gw']['max_diff']:.1e} on {rep['gw']['box']} "
                     f"({rep['gw']['sets']} representations)")
    if "gr" in rep:
        lines.append("-- GR: the re-read's reads of the 64 and the codes again, " + ", ".join(
            f"{k} within {v:.1e}" for k, v in rep["gr"].items())
            + (f"; GU: the first job's untrained heads within {rep['gu']:.1e}" if "gu" in rep else ""))
    if "stopped" in rep:
        lines.append(f"STOPPED: {rep['stopped']}")
    else:
        lines.append(f"-- {rep['people']} people; own-part reads under O -> W, {'/'.join(GROUPS)} (share of W's fits at its "
                     "grid's end)")
        for s, x in rep["sets"].items():
            lines.append(f"   {s:34s} " + ", ".join(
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
        for title, per in (*rep["comparisons"].items(), *rep["described"].items()):
            head = "rule R256b" if title in (A, B) else "described"
            for g in (*RULE_GROUPS, "VENT"):
                lines.append(f"   {head if g in RULE_GROUPS else 'described'}, {title}, {g}: " + " | ".join(
                    f"{'s' + s + ' ' if s != '-' else ''}{fmt(c[g]['W'])}; {fmt(c[g]['O'])}; {fmt(c[g]['shift'])}"
                    for s, c in per.items()))
        for g, v in rep["verdicts"].items():
            ends = ", ".join(f"{s} {'not judged' if x is None else format(x, '.2f')}" for s, x in v["at the grid's end"].items())
            lines.append(f"rule R256b {g}: {v['outcome'].upper()}: the code below the 64 in {v['seeds short']} seeds; the "
                         "code against the 32 "
                         + ", ".join(f"s{s} {c}" for s, c in v["calls"].items()) + f"; the 32 against the 64 {v['width']}; "
                         f"at the grid's end: {ends}")
        lines.append(f"VERDICT R256b (margin {rep['margin']:g}, under W): {rep['verdict']}; what follows: {rep['follows']}")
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
    for k in ("bank", "bank1", "work", "parcels", "kept", "cached256", "reread"):
        p.add_argument(f"--{k}", required=True)
    for k in ("exports156", "ae96", "ae96-untrained", "floors", "stage150", "manifest", "anchors", "freesurfer"):
        p.add_argument(f"--{k}")
    p.add_argument("--jobs", type=int, default=16)
    p.add_argument("--subjects-from-bank", action="store_true", help="PC stand-in test only")
    a = p.parse_args(argv)
    score(a.out, a)


if __name__ == "__main__":
    main()

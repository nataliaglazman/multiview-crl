"""Stage 256's export of the adopted code (rule R256x and its gates in causal/stage256/NOTES.md, written 18 Dec 13:37 before
this code and before any of its numbers). The user adopted the two-view code on SimCLR's frozen features as the study's
ADNI box code on 18 Dec; other stages load a code as one file per seed for everyone in the bank, from heads fitted on
the bank's training people. This writes those files and checks them.

For each seed (42, 1, 2) one head is trained as the first job trained its same-split heads: heads256.train, unchanged,
fitted on the bank's training people and stopped on its validation people, from the kept half-precision box features,
on one CPU thread. Per seed, in EXPORTS on the cluster (per-subject data; none of it enters the report):
    s{seed}.npz        stage 218's form: {split}_ids, {split}_t1, {split}_flair (people, boxes, 32) float32, meta
    head_s{seed}.pt    the head's weights and its inputs' means and SDs
Both carry the prefix "pending_" until rule R256x accepts the export.
R256x: accepted when, under the repaired reader W, the export's T1 side reads level with the adopted (cross-fitted) code
    of the same seed, in every seed and in each of MTL, DGM and VENT: not at least .03 away with the paired 95% interval
    clear of zero (1,000 resamples of people, seed 256). Not judged (and not accepted) when W takes its largest gamma or
    alpha in more than a tenth of the fits of an export or a code, in any group.
Gates (each stops the job; nothing gets a final name):
    G1, G3  as width256.py's, without the 1 mm bank: stage 156's people and targets rebuild exactly; the kept features
            are for the bank's people in its order; every kept cross-fitted head's input means are its own fold's;
    GT      every new head matches the validation people's two scans at least ten times above chance;
    GX      on the files as written and read back: each loads through score218.load_view for both scans; every number
            equals a plain recomputation from the kept features and the saved head within a thousandth of the unit's
            spread; the test people's two codes, read back from the file, match at least ten times above chance;
    GW      first: W held to O's settings equals O within 1e-6 on box 214, for all six representations;
    GR      O and W give the re-read's reads of the three cross-fitted codes again, within .002;
    every number is finite; no ID-like string in the report.
Described: the export's reads under O beside the first job's same-split reads; each head's training beside the first
job's; the same gains under O.

Reused unchanged: heads256 (the training), reread256's readers, families and checks of the kept heads, core257, core254
and score257's Family in the versions the re-read ran with, score256's names, score218's load_view, stage 235's layout,
stages 212, 179 and 156 as in reread256.

    python export256.py OUT.json --bank BANK96 --work WORK --parcels PARCELS212.NPZ --kept DIR --exports DIR
        --cached256 FIRST_SCORE.json --reread REREAD_SCORE.json [stage 156's other inputs] [--jobs 16]
    python export256.py rules OUT.json [--summary TXT]

Everything written to OUT.json is an aggregate over people.
"""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

import core235 as K
import core257 as W
import reread256 as RR
import score256 as SC

STAGE, PART = 256, "adni export"
GROUPS, SEEDS, SPLITS, VIEWS, READERS = SC.GROUPS, SC.SEEDS, SC.SPLITS, SC.VIEWS, RR.READERS
MARGIN, SEED, RESAMPLES, MATCH = SC.MARGIN, SC.SEED, 1000, SC.MATCH
READ_TOL, SAME_TOL, MEAN_TOL, SAME_BOX = RR.READ_TOL, RR.SAME_TOL, RR.MEAN_TOL, RR.SAME_BOX
SAME_CODE = 1e-3  # GX: the file against a plain recomputation, in units of each unit's spread over people
UNITS = 32
EXPORT, CODE, FIRST = "export s{}", RR.CODE, "same-split code s{}"
EXPORTS, CODES = tuple(EXPORT.format(s) for s in SEEDS), tuple(CODE.format(s) for s in SEEDS)
NPZ, HEAD, PENDING = "s{}.npz", "head_s{}.pt", "pending_"
THEN = ("fit", "held", "loss", "step", "top1", "chance", "stopped")
GAINS = "export minus the adopted code"
FOLLOWS = {"accepted": "other stages load the adopted code from the exports folder's s{seed}.npz; head_s{seed}.pt codes "
                       "new people",
           "not accepted": "the files keep their pending_ names and are not used; nothing more is done without the user",
           "not judged": "the files keep their pending_ names and are not used; nothing more is done without the user"}


# --- the rule --------------------------------------------------------------------------------------------------------


def outcome(gains, ends):
    """R256x. `gains`: {seed: {group: core257.gains' dict}}, the export minus the adopted code; `ends`: {representation:
    {group: W's share of fits at its grid's end, or None}}. Returns (word, {seed: {group: call under W}})."""
    calls = {s: {g: W.call(*c[g]["W"], MARGIN) for g in GROUPS} for s, c in gains.items()}
    if any(x is not None and x > W.GRID_END for per in ends.values() for x in per.values()):
        return "not judged", calls
    return ("accepted" if all(v == "level" for c in calls.values() for v in c.values()) else "not accepted"), calls


def earlier(first, again):
    """From the first job's and the re-read's reports: the re-read's reads of the cross-fitted codes under both readers
    (gate GR), the first job's reads of its same-split heads under O and those heads' training (described)."""
    then = {CODE.format(s): {r: {g: float(again["sets"][CODE.format(s)]["reads"][r][g]) for g in GROUPS} for r in READERS}
            for s in SEEDS}
    same = {EXPORT.format(s): {g: float(first["reads"][FIRST.format(s)][g]) for g in GROUPS} for s in SEEDS}
    heads = {str(s): {k: first["heads"][FIRST.format(s)][0][k] for k in THEN} for s in SEEDS}
    return then, same, heads


# --- the files -------------------------------------------------------------------------------------------------------


def train_one(kept, seed, n_train, n_val, steps):
    """One seed's head, as score256.py trained its same-split heads: fitted on the bank's training people, stopped on
    its validation people; here from the kept half-precision features, on one CPU thread."""
    import torch

    import heads256 as H

    torch.set_num_threads(1)
    x = torch.from_numpy(np.load(Path(kept) / "simclr_box_features.npz")["features"].astype(np.float32))
    return H.train(x, np.arange(n_train), np.arange(n_train, n_train + n_val), seed, "cpu", steps)


def write(folder, seed, codes, state, ids, sizes, meta):
    """One seed's export and head, under pending names. `codes` is (2 scans, boxes, people, units) with the people in
    the bank's order (train, val, test); `ids` are theirs."""
    import torch

    arrays, at = {}, 0
    for sp, k in zip(SPLITS, sizes):
        for v, view in enumerate(VIEWS):
            arrays[f"{sp}_{view}"] = np.ascontiguousarray(codes[v, :, at:at + k].transpose(1, 0, 2), dtype=np.float32)
        arrays[f"{sp}_ids"] = np.asarray(ids[at:at + k]).astype(str)
        at += k
    part = Path(folder) / ("writing_" + NPZ.format(seed))
    np.savez(part, meta=json.dumps(meta), **arrays)
    os.replace(part, Path(folder) / (PENDING + NPZ.format(seed)))
    torch.save({k: state[k] for k in ("w", "mean", "sd")}, Path(folder) / (PENDING + HEAD.format(seed)))


def file_check(path, head, features, ids, sizes):
    """Gate GX's numbers for one seed's files as read back from disk. `features` (2, boxes, people, channels) float32,
    as the head was trained on. Returns {"same": the largest difference between the file and a plain recomputation
    ((x - mean) / (sd + 1e-6)) @ w, in units of the unit's spread over people; "match": the test people's match rate
    from the file; "chance"}. ValueError when the file is not in stage 218's form for these people."""
    import torch

    import heads256 as H

    e = np.load(path)
    state = {k: v.numpy().astype(np.float64) for k, v in torch.load(head, weights_only=True).items()}
    boxes, units = features.shape[1], state["w"].shape[-1]
    got, at = {v: [] for v in VIEWS}, 0
    for sp, k in zip(SPLITS, sizes):
        if f"{sp}_ids" not in e.files or e[f"{sp}_ids"].astype(str).tolist() != list(map(str, ids[at:at + k])):
            raise ValueError(f"{Path(path).name} does not hold the bank's {sp} people in the bank's order")
        for view in VIEWS:
            key = f"{sp}_{view}"
            if key not in e.files or e[key].shape != (k, boxes, units) or e[key].dtype != np.float32:
                raise ValueError(f"{Path(path).name}: {key} is missing or is not ({k}, {boxes}, {units}) float32")
            if not np.isfinite(e[key]).all():
                raise ValueError(f"{Path(path).name}: {key} is not finite")
            got[view].append(e[key])
        at += k
    worst = 0.0
    for v, view in enumerate(VIEWS):
        plain = ((features[v].astype(np.float64) - state["mean"][v]) / (state["sd"][v] + 1e-6)) @ state["w"][v]
        spread = plain.std(1, keepdims=True)
        mine = np.concatenate(got[view]).transpose(1, 0, 2)  # (boxes, people, units), as the recomputation
        worst = max(worst, float((np.abs(mine - plain) / np.where(spread > 0, spread, 1.0)).max()))
    test = [torch.from_numpy(np.ascontiguousarray(got[view][-1].transpose(1, 0, 2))) for view in VIEWS]
    return {"same": worst, "match": float(H.match(*test)[1].mean()), "chance": 1 / sizes[-1]}


def sha12(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()[:12]


def listed(folder, accepted):
    """The six files as the report names them: under their final names when accepted (finish renames them)."""
    out = []
    for s in SEEDS:
        for name in (NPZ.format(s), HEAD.format(s)):
            p = Path(folder) / (PENDING + name)
            out.append({"file": name if accepted else PENDING + name, "bytes": p.stat().st_size, "sha256": sha12(p)})
    return out


def finish(folder, accepted):
    """Accepted: the pending files take their final names. Otherwise nothing moves."""
    if not accepted:
        return
    for s in SEEDS:
        for name in (NPZ.format(s), HEAD.format(s)):
            if (Path(folder) / name).exists():
                raise SystemExit(f"{name} already exists in {folder}")
    for s in SEEDS:
        for name in (NPZ.format(s), HEAD.format(s)):
            os.replace(Path(folder) / (PENDING + name), Path(folder) / name)


# --- the job ---------------------------------------------------------------------------------------------------------


def score(out, a):
    import torch
    from joblib import Parallel, delayed

    import heads256 as H
    import region_adni as R
    import score179 as S
    import score212 as SC2
    import score218 as S8
    import score235 as S35
    import score257 as S57

    report = {"stage": STAGE, "part": PART, "margin": MARGIN, "seed": SEED, "units": UNITS, "steps limit": a.steps,
              "reader W": {"gammas": list(W.GAMMAS), "alphas": list(W.ALPHAS), "scalings": list(W.SCALINGS)}}
    t_start = time.time()
    folder = Path(a.exports)

    def save():
        report["seconds"] = round(time.time() - t_start)
        text = json.dumps(report, indent=1)
        if "_S_" in text:
            Path(out).write_text(json.dumps({"stage": STAGE, "part": PART, "stopped": "an ID-like string in the report"}) + "\n")
            raise SystemExit(f"stage {STAGE} export stops: an ID-like string in the report")
        Path(out).write_text(text + "\n")

    def stop(reason):
        for k in ("sets", "comparisons", "calls", "verdict", "accepted", "follows", "files"):
            report.pop(k, None)  # a failed gate leaves no reads, no verdict and no file under a final name
        report["stopped"] = reason
        save()
        raise SystemExit(f"stage {STAGE} export stops: {reason}")

    def note(text):
        print(f"{text} ({time.time() - t_start:.0f} s)", flush=True)

    first, again = (json.loads(Path(p).read_text()) for p in (a.cached256, a.reread))
    if "stopped" in first or "stopped" in again:
        stop("the first job's or the re-read's score.json is a stopped report")
    try:
        then, same_split, then_heads = earlier(first, again)
    except (KeyError, IndexError, TypeError) as e:
        stop(f"an earlier report lacks a read ({e})")
    taken = [name for s in SEEDS for name in (NPZ.format(s), HEAD.format(s)) if (folder / name).exists()]
    if taken:
        stop(f"an export already exists under its final name ({', '.join(taken)})")
    if a.steps != H.STEPS and not a.subjects_from_bank:
        stop(f"--steps {a.steps} is for the stand-in test; the recipe trains at most {H.STEPS} steps")

    # G3: the boxes and the kept features (as width256.py, without the 1 mm bank)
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
    note(f"G3 passes: {boxes} boxes; kept features {x.shape} for the bank's {len(ids)} people")

    # G1: people, targets and the corrected readout's honest targets (as the first job, the re-read and the control)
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
    report["bank"] = dict(zip(SPLITS, map(int, sizes)))
    order = list(named.values())
    folds = [row[te] for _, te in splits]
    held = {}
    for s in SEEDS:  # the adopted code: each outer fold's codes from its own kept head (as reread256.py)
        states = torch.load(Path(a.kept) / f"heads_s{s}.pt", weights_only=True)
        if len(states) != len(folds):
            stop(f"G3: seed {s} has {len(states)} kept heads for {len(folds)} folds")
        for f, (fold, state) in enumerate(zip(folds, states)):
            off = RR.mean_gap(x, state, H.people_of(fold, everyone, s * 100 + f)[0])
            if not off <= MEAN_TOL:
                stop(f"G3: seed {s}'s head {f} was not fitted on its fold's people (input means off by {off:.1e} SD)")
            if state["w"].shape[-1] != UNITS:
                stop(f"G3: seed {s}'s head {f} has {state['w'].shape[-1]} units")
        codes = RR.codes_of(x, states, row)
        held[CODE.format(s)] = {b: [c[0, b] for c in codes] for b in order}
        del codes, states
    save()
    note(f"G1 passes: {n} people scored, {everyone} in the bank; every kept head's input means are its fold's")

    # the three heads, side by side, each on one thread
    made = Parallel(n_jobs=min(len(SEEDS), a.jobs), backend="loky", max_nbytes=None)(
        delayed(train_one)(a.kept, s, n_train, sizes[1], a.steps) for s in SEEDS)
    report["heads"] = {str(s): {"here": rec, "first job": then_heads[str(s)]} for s, (_, _, rec) in zip(SEEDS, made)}
    for s, (codes, state, rec) in zip(SEEDS, made):
        if codes.shape != (2, boxes, everyone, UNITS) or not np.isfinite(codes).all():
            stop(f"seed {s}'s codes have shape {codes.shape} or are not finite")
        if rec["fit"] != n_train or rec["held"] != sizes[1]:
            stop(f"seed {s}'s head was fitted on {rec['fit']} people and stopped on {rec['held']}")
        if not rec["top1"] >= MATCH * rec["chance"]:
            stop(f"GT: seed {s}'s head matches the validation people only {rec['top1'] / rec['chance']:.1f} times above chance")
    save()
    note("GT passes: " + "; ".join(f"seed {s} stops best at step {rec['step']}, matches {rec['top1']:.2f}"
                                   for s, (_, _, rec) in zip(SEEDS, made)))

    # the files, under pending names, then read back from disk
    folder.mkdir(parents=True, exist_ok=True)
    report["gx"] = {}
    for s, (codes, state, rec) in zip(SEEDS, made):
        meta = {"stage": STAGE, "seed": s, "boxes": boxes, "units": UNITS, "views": list(VIEWS),
                "features": "frozen OpenMind SimCLR (ResEnc-L), 128 channels at 4 mm averaged per GEO256 box (kept half "
                            "precision)", "head": "one linear map per box and scan (heads256.train)",
                "fitted on": "the bank's training people", "stopped on": "the bank's validation people",
                "step": rec["step"], "rule": "R256x, causal/stage256/NOTES.md"}
        write(folder, s, codes, state, ids, sizes, meta)
    del made
    for s in SEEDS:
        path = folder / (PENDING + NPZ.format(s))
        try:
            gx = file_check(path, folder / (PENDING + HEAD.format(s)), x, ids, sizes)
            sides = [S8.load_view(path, view, a.bank, people, where) for view in VIEWS]
        except (ValueError, OSError, KeyError) as e:
            stop(f"GX: {e}")
        report["gx"][str(s)] = gx
        if any(v.shape != (n, boxes, UNITS) or not np.isfinite(v).all() for v in sides):
            stop(f"GX: seed {s}'s file gives shapes {[v.shape for v in sides]} for the scored people")
        if not gx["same"] <= SAME_CODE:
            stop(f"GX: seed {s}'s file is not its head's code (off by {gx['same']:.1e} of a unit's spread)")
        if not gx["match"] >= MATCH * gx["chance"]:
            stop(f"GX: seed {s}'s test people match only {gx['match'] / gx['chance']:.1f} times above chance in the file")
        held[EXPORT.format(s)] = {b: sides[0][:, b] for b in order}
        del sides
    del x
    save()
    note("GX passes: the files are their heads' codes within " + ", ".join(f"{v['same']:.1e}" for v in report["gx"].values())
         + "; test people match " + ", ".join(f"{v['match']:.2f}" for v in report["gx"].values()))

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

    # O first: gate GR's O part, before W's longer pass
    old = read_all("O")
    members = {k: {r["box"]: r["reads"][k] for r in old} for k in held}
    now = {k: {g: RR.old_read(members[k], lay, g) for g in GROUPS} for k in held}
    del members
    report["old reads"] = {**{k: {g: [now[k][g], then[k]["O"][g]] for g in GROUPS} for k in CODES},
                           **{k: {g: [now[k][g], same_split[k][g]] for g in GROUPS} for k in EXPORTS}}
    off = {k: max(abs(p - q) for p, q in report["old reads"][k].values()) for k in (*CODES, *EXPORTS)}
    report["gr"], report["same-split gap"] = {"O": max(off[k] for k in CODES)}, max(off[k] for k in EXPORTS)
    worst = max(CODES, key=off.get)
    if not off[worst] <= READ_TOL:
        stop(f"GR: O does not reproduce the re-read's reads ({worst}: " + ", ".join(
            f"{g} {p:.4f} against {q:.4f}" for g, (p, q) in report["old reads"][worst].items()) + ")")
    save()
    note(f"GR, O: the re-read's reads of the three codes again within {report['gr']['O']:.1e}; the export under O is within "
         f"{report['same-split gap']:.3f} of the first job's same-split reads")

    new = read_all("W")
    fam = RR.families(old, new, lay)
    del old, new
    report["new reads"] = {k: {g: [fam[k].read(lay, "W", g), then[k]["W"][g]] for g in GROUPS} for k in CODES}
    off = {k: max(abs(p - q) for p, q in v.values()) for k, v in report["new reads"].items()}
    report["gr"]["W"] = max(off.values())
    worst = max(off, key=off.get)
    if not off[worst] <= READ_TOL:
        stop(f"GR: W does not reproduce the re-read's reads ({worst}: " + ", ".join(
            f"{g} {p:.4f} against {q:.4f}" for g, (p, q) in report["new reads"][worst].items()) + ")")

    def gains(p, q):
        w, o = ((fam[p].pred[r], fam[q].pred[r]) for r in ("W", "O"))
        return {g: W.gains(lay.tu, w, o, lay.ms[g], lay.wu[g], SEED, RESAMPLES) for g in GROUPS}

    report["sets"] = {k: f.report(lay, names) for k, f in fam.items()}
    comp = {str(s): gains(EXPORT.format(s), CODE.format(s)) for s in SEEDS}
    ends = {k: report["sets"][k]["at the grid's end"] for k in (*EXPORTS, *CODES)}
    word, calls = outcome(comp, ends)
    if not all(np.isfinite(v).all() for c in comp.values() for per in c.values() for v in per.values()):
        stop("a gain or an interval is not finite")
    report["comparisons"], report["calls"] = {GAINS: comp}, calls
    report["verdict"], report["accepted"], report["follows"] = word, word == "accepted", FOLLOWS[word]
    report["files"] = listed(folder, report["accepted"])
    report["seconds"] = round(time.time() - t_start)
    if "_S_" in json.dumps(report):
        stop("an ID-like string in the report")
    finish(folder, report["accepted"])
    save()
    note(f"R256x: {word}")


# --- the report ------------------------------------------------------------------------------------------------------


def fmt(d):
    return f"{d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]"


def rules(path, summary=None):
    rep = json.loads(Path(path).read_text())
    lines = ["== Stage 256, ADNI: the adopted two-view code exported for everyone in the bank (rule R256x)"]
    for s, h in rep.get("heads", {}).items():
        x, y = h["here"], h["first job"]
        lines.append(f"-- head, seed {s}: fitted on {x['fit']} people, stopped on {x['held']}; best at step {x['step']} "
                     f"(the first job's {y['step']}), held-back loss {x['loss']:.3f} ({y['loss']:.3f}), match rate "
                     f"{x['top1']:.3f} ({y['top1']:.3f}; chance {x['chance']:.4f})")
    for s, g in rep.get("gx", {}).items():
        lines.append(f"-- GX, seed {s}: the file is its head's code within {g['same']:.1e} of a unit's spread; test people "
                     f"match {g['match']:.3f} (chance {g['chance']:.4f})")
    if "gw" in rep:
        lines.append(f"-- GW: W held to O's settings equals O within {rep['gw']['max_diff']:.1e} on {rep['gw']['box']} "
                     f"({rep['gw']['sets']} representations)")
    if "gr" in rep:
        lines.append("-- GR: the re-read's reads of the three cross-fitted codes again: O within "
                     f"{rep['gr']['O']:.1e}" + (f", W within {rep['gr']['W']:.1e}" if "W" in rep["gr"] else ""))
    if "old reads" in rep:
        lines.append(f"-- described, under O, {'/'.join(GROUPS)}, here against the first job's same-split heads: " + "; ".join(
            f"{k} " + ", ".join(f"{rep['old reads'][k][g][0]:.3f} ({rep['old reads'][k][g][1]:.3f})" for g in GROUPS)
            for k in EXPORTS))
    if "stopped" in rep:
        lines.append(f"STOPPED: {rep['stopped']}")
    else:
        lines.append(f"-- {rep['people']} people; own-part reads under O -> W, {'/'.join(GROUPS)} (share of W's fits at its "
                     "grid's end)")
        for s, x in rep["sets"].items():
            lines.append(f"   {s:12s} " + ", ".join(
                f"{x['reads']['O'][g]:.3f} -> {x['reads']['W'][g]:.3f} ("
                + ("not judged" if x["at the grid's end"][g] is None else format(x["at the grid's end"][g], ".2f")) + ")"
                for g in GROUPS))
        for g in GROUPS:
            for s, c in rep["comparisons"][GAINS].items():
                lines.append(f"   rule R256x, {g} seed {s}, {GAINS}: under W {fmt(c[g]['W'])} -> {rep['calls'][s][g]}; "
                             f"under O {fmt(c[g]['O'])}")
        lines.append("-- files: " + "; ".join(f"{f['file']} {f['bytes']} bytes {f['sha256']}" for f in rep["files"]))
        lines.append(f"VERDICT R256x (margin {rep['margin']:g}, under W): {rep['verdict'].upper()}; what follows: {rep['follows']}")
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
    import heads256 as H

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out")
    for k in ("bank", "work", "parcels", "kept", "exports", "cached256", "reread"):
        p.add_argument(f"--{k}", required=True)
    for k in ("exports156", "ae96", "ae96-untrained", "floors", "stage150", "manifest", "anchors", "freesurfer"):
        p.add_argument(f"--{k}")
    p.add_argument("--jobs", type=int, default=16)
    p.add_argument("--subjects-from-bank", action="store_true", help="PC stand-in test only")
    p.add_argument("--steps", type=int, default=H.STEPS, help="PC stand-in test only: the most steps a head trains")
    a = p.parse_args(argv)
    score(a.out, a)


if __name__ == "__main__":
    main()

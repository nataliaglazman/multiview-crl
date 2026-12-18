"""Stage 256 (rules in causal/stage256/NOTES.md, written 17 Dec 18:42 before any code or result): does a two-view (T1-FLAIR)
code trained on SimCLR's frozen features keep the regional anatomy those features hold?

Stage 252's SimCLR encoder (frozen) turns each 1 mm scan into 128 channels at 4 mm, averaged over each of stage 212's 256
boxes. Linear heads (heads256.py) map a box's 128 numbers to 32 units, trained with stage 213's InfoNCE between a person's
two scans. One head per outer fold of stage 235's corrected readout, trained without that fold's people.
R256: MTL or DGM is kept when two of the three seeds read at least .03 above stage 218's code of the same seed and above
    the boxes' T1 components, both paired 95% intervals above zero.
Gates (each stops the job with no verdict):
    G1  stage 156's people and targets rebuild exactly;
    G2  within .002: the T1 components and stage 218's codes reproduce stage 235's corrected reads, and SimCLR's averaged
        4 mm features reproduce stage 252's;
    G3  the two banks hold the same people in the same order; stage 190's alignment check; the window fits;
    G4  SimCLR's weights are the PC's (sha256) and give the PC's features for a fixed synthetic volume;
    G5  every number is finite; every SimCLR head matches held-back people at least ten times above chance; every seed's
        code reads VENT's raw measures at .50 or more. (heads256.py stops if a head would see a person it is read on.)
Described: the code against its own input features and against untrained heads; the same training on the box's own
voxels; heads trained as stage 218's codes were; FLAIR; VENT; the boxes chosen; each head's training.

Reused unchanged: stage 252's window, cells, components and readers (score252) and networks (nets252); stage 235's
score235 and core235; stage 218's load_view; stage 213's infonce and top1; stages 223, 212, 190, 179 and 156 as there.

    python score256.py OUT.json --bank BANK96 --bank1 BANK192 --work WORK --parcels PARCELS212.NPZ --cached235 S235.json
        --cached252 S252.json --codes218 DIR --nets DIR --keep DIR [stage 252's other inputs] [--jobs 30]
    python score256.py rules OUT.json [--summary TXT]

DIR (codes218) holds s{seed}_160k.npz. DIR (keep) receives the box features and the heads' weights: per-person data that
stays on the cluster. Everything written to OUT.json is an aggregate over people.
"""

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

import core235 as K
import score252 as Z

STAGE = 256
GROUPS, RULE_GROUPS, SEEDS, VIEWS, SPLITS = ("VENT", "MTL", "DGM"), ("MTL", "DGM"), (42, 1, 2), ("t1", "flair"), Z.SPLITS
MARGIN, NEED = 0.03, 2
READ_TOL, VENT_RAW, MATCH = 0.002, 0.50, 10.0
SEED = 256  # the paired resamples
NET, LEVEL, SET, DESIGN = "simclr", "4mm", "GEO256", "corrected"
WIDE = 128  # the voxel control's components per box and scan: as many as SimCLR's channels
T1, FEATURES = "T1 components", "SimCLR features"


# --- the rule --------------------------------------------------------------------------------------------------------


def clears(c, margin=MARGIN):
    """One seed and group: at least the margin above stage 218's code and above the T1 components, intervals above zero."""
    return all(c[k]["gain"] >= margin and c[k]["interval"][0] > 0 for k in ("own", "t1"))


def verdict(comp, margin=MARGIN):
    """{group: {"seeds": how many clear both, "kept": True when at least two do}} for MTL and DGM."""
    n = {g: sum(clears(comp[s][g], margin) for s in comp) for g in RULE_GROUPS}
    return {g: {"seeds": k, "kept": k >= NEED} for g, k in n.items()}


def words(v):
    return "; ".join(f"{g} {'kept' if x['kept'] else 'not kept'} ({x['seeds']} of {len(SEEDS)} seeds)" for g, x in v.items())


def follows(v):
    if v["MTL"]["kept"]:
        return ("the two-view code on SimCLR's features is proposed as the study's ADNI box code, and training SimCLR itself "
                "with the two-view loss can be proposed, with its own rules; the user decides")
    return ("SimCLR's features are used as they are; no network is trained from SimCLR with this loss")


# --- features and readers --------------------------------------------------------------------------------------------


def averaged(nets, bank1, win, boxes, device):
    """{view: {split: (people, boxes, 128) float32}}: SimCLR's 4 mm channels averaged over each box, from stage 252's
    float16 cells; and whether every number was finite."""
    import torch

    import nets252 as N

    net, kind = N.load(nets, NET, device), N.KIND[NET]
    at, box = (torch.from_numpy(x[LEVEL]).to(device) for x in (win.kept, win.box))
    count = torch.bincount(box, minlength=boxes).float()
    out, finite = {v: {} for v in VIEWS}, True
    for v in VIEWS:
        for sp in SPLITS:
            path = Path(bank1) / f"{sp}_{v}.npy"
            rows = []
            for x in Z.windows(path, kind, win.start1, win.size1):
                m = N.maps(net, kind, torch.from_numpy(x).to(device))[LEVEL].flatten(1)[:, at].half().float()
                rows.append((torch.zeros((len(m), boxes), device=device).index_add_(1, box, m) / count).T.cpu().numpy())
            out[v][sp] = np.stack(rows)
            finite = finite and bool(np.isfinite(out[v][sp]).all())
    return out, finite


def voxel_components(train, everyone, k=WIDE, device="cpu"):
    """One box's top k components of its 2 mm voxels, fitted on the bank's training people, for everyone in the bank."""
    import torch

    xt = torch.from_numpy(np.asarray(train, np.float32)).to(device)
    mean = xt.mean(0)
    vals, vecs = torch.linalg.eigh(((xt - mean) @ (xt - mean).T).double())
    basis = (xt - mean).T @ (vecs[:, -k:] / vals[-k:].clamp_min(1e-12).sqrt()).float()
    return ((torch.from_numpy(np.asarray(everyone, np.float32)).to(device) - mean) @ basis).cpu().numpy()


def read_cross(name, codes, honest, u, splits):
    """The corrected readout of a cross-fitted code: outer fold f is fitted and read on the codes of head f, which never saw
    the fold's held people. `codes[f]` is (people, units). With one code for every fold this is core235.corrected_reads."""
    out = {"name": name, "kept": 1.0, "finite": all(bool(np.isfinite(c).all()) for c in codes)}
    if out["finite"]:
        pred, inner = np.zeros(u.shape), np.zeros((len(splits), u.shape[1]))
        for f, split in enumerate(splits):
            centre = honest[f].mean(0)
            p, i = K.reads_folds(np.asarray(codes[f], np.float64), [honest[f] - centre], [split])
            pred[split[1]], inner[f] = p[split[1]] + centre, i[0]
        mu, sd = u.mean(0), u.std(0)
        out[DESIGN] = ((pred - mu) / np.where(sd > 0, sd, 1.0), inner)
    return out


# --- the job ---------------------------------------------------------------------------------------------------------


def score(out, a):
    import torch
    from joblib import Parallel, delayed

    import heads256 as H
    import nets252 as N
    import region_adni as R
    import score179 as S
    import score190 as S90
    import score212 as SC2
    import score218 as S8
    import score223 as SC3
    import score235 as S35

    report = {"stage": STAGE, "part": "adni", "margin": MARGIN}
    t_start = time.time()

    def save():
        report["seconds"] = round(time.time() - t_start)
        Path(out).write_text(json.dumps(report, indent=1) + "\n")

    def stop(reason):
        report["stopped"] = reason
        save()
        raise SystemExit(f"stage {STAGE} stops: {reason}")

    def note(text):
        print(f"{text} ({time.time() - t_start:.0f} s)", flush=True)

    c235, c252 = (json.loads(Path(p).read_text()) for p in (a.cached235, a.cached252))
    if "stopped" in c235 or "stopped" in c252:
        stop("stage 235's or stage 252's score.json is a stopped report")
    try:
        then = c235["comparisons"][DESIGN]
        published = {T1: {g: then["R223a"][g]["read"] for g in GROUPS},
                     FEATURES: {g: c252["reads"][f"{NET} {LEVEL} {Z.AVERAGED}"][g] for g in GROUPS},
                     **{f"own s{s}": {g: then["D218"][g][str(s)]["read"] for g in GROUPS} for s in SEEDS}}
    except KeyError as e:
        stop(f"a published read is missing ({e})")

    # G4: SimCLR is the PC's
    device = "cuda" if torch.cuda.is_available() else "cpu"
    parity = json.loads((Path(a.nets) / "parity252.json").read_text())
    wrong, gap = N.check(a.nets, NET, parity, device)
    report["network"] = {"torch": [torch.__version__, parity["torch"]], "gap": gap,
                         "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu"}
    if wrong:
        stop(f"G4: {wrong}")
    save()
    note(f"G4 passes: SimCLR is the PC's (difference {gap:.1e} of a map's spread)")

    # G3: the 1 mm bank beside the 2 mm one, the boxes and the window
    if not S90.same_subjects(a.bank1, a.bank):
        stop("G3: the 1 mm and 2 mm banks do not hold the same people in the same order")
    try:
        offsets = S90.grid_offsets(a.bank1, a.bank)
    except SystemExit as e:
        stop(f"G3: {e}")
    al = S90.alignment(a.bank1, a.bank, offsets)
    report["alignment"] = al
    if not S90.aligned(al):
        stop("G3: alignment fails: "
             + "; ".join(f"{v} r {min(x['r']):.4f} (best shifted {max(x['best_shifted']):.4f})" for v, x in al.items()))
    parcels = np.load(a.parcels)
    labels, domain = parcels[SET], parcels["domain"].astype(bool)
    if (labels[~domain] >= 0).any() or (labels[domain] < 0).any():
        stop("the boxes do not fill the domain")
    named = SC2.parcel_names(SET, labels)
    boxes = len(named)
    if sorted(named.values()) != list(range(boxes)):
        stop("the boxes are not numbered from 0")
    res1 = json.loads((Path(a.bank1) / "bank_meta.json").read_text())["res"]
    try:
        win = Z.Window(labels, domain, offsets, res1, N.STEP, N.SIDES)
    except ValueError as e:
        stop(f"G3: {e}")
    cells = np.bincount(win.box[LEVEL], minlength=boxes)
    if cells.min() == 0:
        stop("a box holds no 4 mm cell")
    report["window"] = {"size_mm": win.size1.tolist(), "start_1mm": win.start1.tolist(), "boxes": boxes,
                        "cells_per_box": [int(cells.min()), int(np.median(cells)), int(cells.max())]}
    save()
    note(f"G3 passes: alignment r {min(min(x['r']) for x in al.values()):.4f}; {boxes} boxes, 4 mm cells per box "
         f"{report['window']['cells_per_box']}")

    # G1: people, targets and the corrected readout's honest targets
    z, _, _, _ = R.load_work(Path(a.work))
    groups = R.column_groups()
    if a.subjects_from_bank:  # the PC stand-in test only
        people, z_re = np.array(list(R.bank_index(a.bank))), z
    else:
        people, z_re, _ = S.subjects_156(a)
    if len(people) != len(z) or not np.allclose(z_re, z, atol=1e-9):
        stop(f"G1: stage 156's people could not be rebuilt ({len(people)} against {len(z)} rows)")
    n = len(people)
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
    honest, u, raw = Z.with_raw_vent(lay, z, groups["VENT"])
    where = R.bank_index(a.bank)
    sizes = [len(np.load(Path(a.bank) / f"{sp}_ids.npy", allow_pickle=True)) for sp in SPLITS]
    start = dict(zip(SPLITS, np.cumsum([0, *sizes[:-1]])))
    row = np.array([start[where[s][0]] + where[s][1] for s in people])  # each scored person's place in the whole bank
    everyone = int(sum(sizes))
    if len(set(row.tolist())) != n:
        stop("G1: a person is scored twice")
    report["bank"] = dict(zip(SPLITS, map(int, sizes)))
    save()
    note(f"G1 passes: {n} people scored, {everyone} in the bank; honest targets built")

    res, sets = {}, {}

    def read_all(tag, tasks):
        """Read every box of one family: `tasks` maps a box's name to (reader, its arguments)."""
        names = list(tasks)
        for b in range(0, len(names), Z.BATCH):
            done = Parallel(n_jobs=a.jobs, backend="loky", max_nbytes=None)(
                delayed(fn)(f"{tag}|{c}", *args, honest, u, splits) for c, (fn, args) in
                ((c, tasks[c]) for c in names[b:b + Z.BATCH]))
            bad = [r["name"] for r in done if not r["finite"]]
            if bad:
                stop(f"G5: not finite: {bad[:3]}")
            res.update({r["name"]: r for r in done})
        sets[tag] = [f"{tag}|{c}" for c in names]
        return {g: S35.family(lay, sets[tag], res, DESIGN, g)[0] for g in GROUPS}

    def same(tag, got):
        """Gate G2 for one family."""
        report.setdefault("read_check", {})[tag] = {g: [got[g], published[tag][g]] for g in GROUPS}
        off = max(abs(got[g] - published[tag][g]) for g in GROUPS)
        if off > READ_TOL:
            stop(f"G2: {tag} does not reproduce its published reads: " + ", ".join(
                f"{g} {got[g]:.4f} against {published[tag][g]:.4f}" for g in GROUPS))
        note(f"G2, {tag}: " + ", ".join(f"{g} {got[g]:.3f}" for g in GROUPS) + f" (largest difference {off:.1e})")

    # what the code is compared with: the boxes' T1 components and stage 218's codes
    flat = labels[domain]
    vox = {v: SC3.masked_voxels(a.bank, domain, v) for v in VIEWS}
    scan = {v: np.concatenate([vox[v][sp] for sp in SPLITS]) for v in VIEWS}
    n_train = sizes[0]
    same(T1, read_all(T1, {c: (Z.read_one, (scan["t1"][:n_train, flat == b], scan["t1"][row][:, flat == b]))
                           for c, b in named.items()}))
    for s in SEEDS:
        try:
            own = S8.load_view(Path(a.codes218) / f"s{s}_160k.npz", "t1", a.bank, people, where)
        except (ValueError, OSError, KeyError) as e:
            stop(f"G2: {e}")
        if own.shape[1] != boxes or own.shape[2] > Z.COMPONENTS:
            stop(f"G2: stage 218's codes have shape {own.shape}")
        same(f"own s{s}", read_all(f"own s{s}", {c: (Z.read_one, (own[:, b], own[:, b])) for c, b in named.items()}))
    save()

    # the two inputs of the two-view heads: SimCLR's box averages, and the box's own voxels (described)
    feats, finite = averaged(a.nets, a.bank1, win, boxes, device)
    if not finite:
        stop("G5: SimCLR gives numbers that are not finite")
    x = {"simclr": np.stack([np.concatenate([feats[v][sp] for sp in SPLITS]).transpose(1, 0, 2) for v in VIEWS])}
    del feats
    note("SimCLR's box averages of every T1 and FLAIR scan")
    x["scan"] = np.stack([np.stack([voxel_components(scan[v][:n_train, flat == b], scan[v][:, flat == b], WIDE, device)
                                    for b in named.values()]) for v in VIEWS])
    del vox, scan
    if not np.isfinite(x["scan"]).all():
        stop("G5: the boxes' components are not finite")
    for v, tag in zip((0, 1), (FEATURES, f"{FEATURES}, FLAIR")):
        got = read_all(tag, {c: (Z.read_one, (x["simclr"][v, b, :n_train], x["simclr"][v, b, row])) for c, b in named.items()})
        if v == 0:
            same(tag, got)
    save()

    # the heads, and their codes' reads
    keep = Path(a.keep)
    keep.mkdir(parents=True, exist_ok=True)
    np.savez(keep / "simclr_box_features.npz", features=x["simclr"].astype(np.float16),
             ids=np.concatenate([np.load(Path(a.bank) / f"{sp}_ids.npy", allow_pickle=True).astype(str) for sp in SPLITS]))
    folds = [row[te] for _, te in splits]
    report["heads"] = {}
    for kind, tag in (("simclr", "code"), ("scan", "voxel code")):
        t = torch.from_numpy(x[kind].astype(np.float32))
        for s in SEEDS:
            made = H.crossfit(t, folds, s, device)
            report["heads"][f"{tag} s{s}"] = [rec for _, _, rec in made]
            worst = min(rec["top1"] / rec["chance"] for _, _, rec in made)
            if kind == "simclr":
                torch.save([state for _, state, _ in made], keep / f"heads_s{s}.pt")
                if worst < MATCH:
                    stop(f"G5: a head of seed {s} matches held-back people only {worst:.1f} times above chance")
            codes = [c[:, :, row] for c, _, _ in made]
            del made
            got = read_all(f"{tag} s{s}", {c: (read_cross, ([k[0, b] for k in codes],)) for c, b in named.items()})
            if kind == "simclr":
                read_all(f"{tag} s{s}, FLAIR", {c: (read_cross, ([k[1, b] for k in codes],)) for c, b in named.items()})
                vent = Z.raw_read(res, sets[f"{tag} s{s}"], splits, raw)
                report.setdefault("vent_raw", {})[f"{tag} s{s}"] = vent
                if vent < VENT_RAW:
                    stop(f"G5: seed {s}'s code reads VENT's raw measures at {vent:.2f} (needs {VENT_RAW:.2f})")
            save()
            note(f"{tag} s{s}: five heads, matches {worst:.0f} times chance or more; "
                 + ", ".join(f"{g} {got[g]:.3f}" for g in GROUPS))
    t = torch.from_numpy(x["simclr"].astype(np.float32))
    fit, held = np.arange(n_train), np.arange(n_train, n_train + sizes[1])
    for s in SEEDS:  # described: trained as stage 218's codes were, on the bank's training people
        codes, _, rec = H.train(t, fit, held, s, device)
        report["heads"][f"same-split code s{s}"] = [rec]
        read_all(f"same-split code s{s}", {c: (Z.read_one, (codes[0, b, row], codes[0, b, row])) for c, b in named.items()})
        codes = H.untrained(t, fit, s, device)  # described: the very maps that training started from
        read_all(f"untrained head s{s}", {c: (Z.read_one, (codes[0, b, row], codes[0, b, row])) for c, b in named.items()})
    note("heads trained on the bank's training people, and untrained heads, read")

    fam = {(s, DESIGN, g): S35.family(lay, members, res, DESIGN, g) for s, members in sets.items() for g in GROUPS}
    report["reads"] = {s: {g: fam[(s, DESIGN, g)][0] for g in GROUPS} for s in sets}
    report["picks"] = {s: {g: dict(Counter(c.split("|", 1)[1] for c in fam[(s, DESIGN, g)][2])) for g in GROUPS}
                       for s in sets}
    report["kept_variance"] = {s: {g: float(np.mean([res[c]["kept"] for c in fam[(s, DESIGN, g)][2]])) for g in GROUPS}
                               for s in (T1, FEATURES, f"{FEATURES}, FLAIR")}

    def against(tag, other):
        return {g: S35.compare(lay, fam, tag, other, g, DESIGN, SEED) for g in GROUPS}

    both = {s: {"own": against(f"code s{s}", f"own s{s}"), "t1": against(f"code s{s}", T1)} for s in SEEDS}
    report["comparisons"] = {str(s): {g: {k: both[s][k][g] for k in ("own", "t1")} for g in GROUPS} for s in SEEDS}
    report["described"] = {
        "code minus its input features": {str(s): against(f"code s{s}", FEATURES) for s in SEEDS},
        "code minus an untrained head's": {str(s): against(f"code s{s}", f"untrained head s{s}") for s in SEEDS},
        "code minus the same training on voxels": {str(s): against(f"code s{s}", f"voxel code s{s}") for s in SEEDS},
        "voxel code minus stage 218's": {str(s): against(f"voxel code s{s}", f"own s{s}") for s in SEEDS},
        "same-split code minus the code": {str(s): against(f"same-split code s{s}", f"code s{s}") for s in SEEDS},
        "FLAIR-side code minus SimCLR's FLAIR features": {str(s): against(f"code s{s}, FLAIR", f"{FEATURES}, FLAIR")
                                                          for s in SEEDS}}
    won = verdict(report["comparisons"])
    report["verdict"], report["follows"] = words(won), follows(won)
    save()
    note(f"R256: {report['verdict']}")


# --- the report ------------------------------------------------------------------------------------------------------


def rules(path, summary=None):
    rep = json.loads(Path(path).read_text())
    lines = ["== Stage 256, ADNI: a two-view (T1-FLAIR) code on SimCLR's frozen features, box by box (T1 side)"]
    if "network" in rep:
        x = rep["network"]
        lines.append(f"-- G4: torch {x['torch'][0]} here, {x['torch'][1]} on the PC, {x['device']}; SimCLR's difference from the "
                     f"PC {x['gap'] if x['gap'] is None else format(x['gap'], '.1e')}")
    if "alignment" in rep:
        lines.append("-- G3: alignment r " + ", ".join(f"{v} {min(x['r']):.4f} (best one-voxel shift "
                                                       f"{max(x['best_shifted']):.4f})" for v, x in rep["alignment"].items()))
    if "read_check" in rep:
        lines += [f"-- G2: {t}, here / published: " + ", ".join(f"{g} {p:.4f} / {q:.4f}" for g, (p, q) in c.items())
                  for t, c in rep["read_check"].items()]
    if "vent_raw" in rep:
        lines.append("-- G5: raw VENT reads " + ", ".join(f"{k} {v:.2f}" for k, v in rep["vent_raw"].items()))
    for t, recs in rep.get("heads", {}).items():
        lines.append(f"-- heads, {t}: {len(recs)} trained on {min(r['fit'] for r in recs)}-{max(r['fit'] for r in recs)} people; "
                     f"stopped best at step {min(r['step'] for r in recs)}-{max(r['step'] for r in recs)}; held-back loss "
                     f"{np.mean([r['loss'] for r in recs]):.2f}, match rate {np.mean([r['top1'] for r in recs]):.2f} (chance "
                     f"{np.mean([r['chance'] for r in recs]):.3f})")
    if "stopped" in rep:
        lines.append(f"STOPPED: {rep['stopped']}")
    else:
        lines.append(f"-- {rep['people']} people; own-part reads" + "".join(f"{g:>8s}" for g in GROUPS))
        lines += [f"   {s:32s}" + "".join(f"{r[g]:+8.3f}" for g in GROUPS) for s, r in rep["reads"].items()]
        for g in (*RULE_GROUPS, "VENT"):
            for s, c in rep["comparisons"].items():
                head = "rule R256" if g in RULE_GROUPS else "described"
                lines.append(f"-- {head}, {g} seed {s}: {Z.f3(c[g]['own']['read'])}; minus stage 218's code {Z.gain(c[g]['own'])}; "
                             f"minus the T1 components {Z.gain(c[g]['t1'])}"
                             + (f" -> {'clears both' if clears(c[g], rep['margin']) else 'no'}" if g in RULE_GROUPS else ""))
        for title, per in rep["described"].items():
            for g in GROUPS:
                lines.append(f"-- described, {title}, {g}: " + "; ".join(f"s{s} {Z.gain(c[g])}" for s, c in per.items()))
        for s, p in rep["picks"].items():
            lines.append(f"-- chosen by {s}: " + "; ".join(f"{g} " + ", ".join(f"{c} x{k}" for c, k in p[g].items())
                                                          for g in GROUPS))
        lines.append("-- 64 components keep: " + "; ".join(f"{s} " + ", ".join(f"{g} {v:.0%}" for g, v in k.items())
                                                           for s, k in rep["kept_variance"].items()))
        lines.append(f"VERDICT R256 (margin {rep['margin']:g}): {rep['verdict']}; what follows: {rep['follows']}")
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
    for k in ("bank", "bank1", "work", "parcels", "cached235", "cached252", "codes218", "nets", "keep"):
        p.add_argument(f"--{k}", required=True)
    for k in ("exports156", "ae96", "ae96-untrained", "floors", "stage150", "manifest", "anchors", "freesurfer"):
        p.add_argument(f"--{k}")
    p.add_argument("--jobs", type=int, default=16)
    p.add_argument("--subjects-from-bank", action="store_true", help="PC stand-in test only")
    a = p.parse_args(argv)
    score(a.out, a)


if __name__ == "__main__":
    main()

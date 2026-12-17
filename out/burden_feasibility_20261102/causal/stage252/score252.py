"""Stage 252 (rules in causal/stage252/NOTES.md, written 17 Dec 13:01 before any code or result): do frozen features from
three public pretrained 3D networks read ADNI's MTL and DGM own parts better than the same boxes' T1 components and
than the networks' random twins?

Each subject's 1 mm T1 goes through each network of nets252.py (anatomix, mae, simclr and the two twins) in one fixed
window. Per box of stage 212's GEO256 and per level of the network, the features lie side by side and are reduced to
the training subjects' top 64 components, as the bar does with the box's 2 mm T1 voxels, and read by stage 235's
corrected readout. In each outer fold the box (and level) with the best training-fold score predicts the held rows.
R252: a network reads a group better when its read is at least .05 above the bar's and at least .05 above its twin's,
    both gains' paired 95% intervals above zero. The verdict names each network and group that does, or "none".
Gates (each stops the job with no verdict):
    G1  stage 156's subjects and targets rebuild exactly;
    G2  the bar reproduces stage 235's published corrected T1 reads (VENT, MTL, DGM) within .002;
    G3  the two banks hold the same subjects in the same order; stage 190's alignment check on the 1 mm grid; the window
        lies inside the 1 mm bank;
    G4  each network's weights are the PC's (sha256) and reproduce the PC's features for a fixed synthetic volume;
    G5  every feature is finite; each pretrained network's best box reads VENT's raw measures at .50 or more.
Described: VENT; each ResEnc-L level alone; each box's channels averaged instead of side by side; the boxes and levels
chosen; the share of a box's feature variance that 64 components keep.

Reused unchanged: stage 235's score235 (Layout, family, compare) and core235, stage 223's masked_voxels, stage 212's
parcel_names, stage 190's grid_offsets, alignment, aligned and same_subjects, stage 179's subjects_156 and stage 156's
region_adni.

    python score252.py OUT.json --bank BANK96 --bank1 BANK192 --work WORK --parcels PARCELS212.NPZ --cached235 S235.json
        --nets DIR [--exports156 ... --ae96 ... --ae96-untrained ... --floors ... --stage150 ... --manifest ...
        --anchors ... --freesurfer ...] [--jobs 30] [--subjects-from-bank]
    python score252.py rules OUT.json [--summary TXT]

DIR (nets) holds nets252.py's export. Features never leave memory; everything written to OUT.json is an aggregate over
subjects.
"""

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

import core235 as K

STAGE = 252
GROUPS, RULE_GROUPS = ("VENT", "MTL", "DGM"), ("MTL", "DGM")
TWIN = {"anatomix": "anatomix_twin", "mae": "resenc_twin", "simclr": "resenc_twin"}  # network -> its random twin
ORDER = ("anatomix", "anatomix_twin", "mae", "simclr", "resenc_twin")
BAR, AVERAGED = "T1", "averaged"
MARGIN, READ_TOL, VENT_RAW = 0.05, 0.002, 0.50
SEED = 252  # the paired resamples
SET, DESIGN = "GEO256", "corrected"
COMPONENTS, BATCH = 64, 60  # boxes per batch: two passes of 30 workers
SPLITS = ("train", "val", "test")


# --- the rule --------------------------------------------------------------------------------------------------------


def better(c, margin=None):
    """One network and group: at least the margin above the bar and above the twin, both intervals above zero."""
    m = MARGIN if margin is None else margin
    return all(c[k]["gain"] >= m and c[k]["interval"][0] > 0 for k in ("bar", "twin"))


def verdict(comp, margin=None):
    """{network: [groups it reads better]} for the networks that read any."""
    won = {net: [g for g in RULE_GROUPS if better(comp[net][g], margin)] for net in TWIN}
    return {net: gs for net, gs in won.items() if gs}


def words(won):
    return "; ".join(f"{net} reads {' and '.join(gs)} better" for net, gs in won.items()) or "none"


def follows(won):
    if won:
        return (f"starting the two-view training from {' or '.join(won)} is worth proposing, with its own rules; the "
                f"user decides")
    return "no reason to start the two-view training from public pretrained features"


# --- the window and the boxes' cells ---------------------------------------------------------------------------------


def window(domain, offsets, res1, step):
    """One window for every subject: (start, size) in 2 mm voxels, the domain's bounding box widened to multiples of
    `step` 1 mm voxels. On the 1 mm bank it starts at 2 x start + offsets, so its voxels pair up as the 2 mm bank's do."""
    at = np.argwhere(domain)
    lo, hi = at.min(0), at.max(0) + 1
    side, o = step // 2, np.array(offsets)
    size = -(-(hi - lo) // side) * side
    first = np.maximum(0, np.ceil(-o / 2).astype(int))
    last = np.minimum(np.array(domain.shape), (res1 - o) // 2) - size
    if (last < first).any():
        raise ValueError(f"a window of {size.tolist()} voxels does not fit the banks")
    start = np.clip(lo - (size - (hi - lo)) // 2, first, last)
    if (start > lo).any() or (start + size < hi).any():
        raise ValueError("no window inside the 1 mm bank holds the domain")
    return start, size


def cells(labels, side, k):
    """Per cell of side^3 voxels (C order), the box holding most of its voxels (ties to the lower number); -1 where no
    voxel belongs to a box."""
    if side == 1:
        return labels.ravel().astype(int)
    n = [s // side for s in labels.shape]
    c = labels.reshape(n[0], side, n[1], side, n[2], side).transpose(0, 2, 4, 1, 3, 5).reshape(int(np.prod(n)), -1)
    count = np.zeros((len(c), k), np.int32)
    for j in range(c.shape[1]):
        m = np.flatnonzero(c[:, j] >= 0)
        np.add.at(count, (m, c[m, j]), 1)
    return np.where(count.sum(1) > 0, count.argmax(1), -1)


class Window:
    """Where every scan is cut and which box each cell of each level belongs to."""

    def __init__(self, labels, domain, offsets, res1, step, sides):
        self.start, self.size = window(domain, offsets, res1, step)  # 2 mm voxels
        self.start1, self.size1 = 2 * self.start + np.array(offsets), 2 * self.size  # 1 mm voxels
        inside = np.where(domain, labels, -1)[tuple(slice(b, b + s) for b, s in zip(self.start, self.size))]
        owner = {level: cells(inside, side, int(labels.max()) + 1) for level, side in sides.items()}
        self.kept = {level: np.flatnonzero(o >= 0) for level, o in owner.items()}  # a level's cells that have a box
        self.box = {level: o[o >= 0] for level, o in owner.items()}  # and that box


# --- features --------------------------------------------------------------------------------------------------------


def windows(path, kind, start, size, workers=8, chunk=32):
    """Every scan of one split, prepared for `kind` and cut to the window, in bank order."""
    from concurrent.futures import ThreadPoolExecutor

    import nets252 as N

    arr = np.load(path, mmap_mode="r")
    cut = tuple(slice(int(a), int(a + s)) for a, s in zip(start, size))
    with ThreadPoolExecutor(workers) as pool:
        for s in range(0, len(arr), chunk):
            yield from pool.map(lambda i: N.prepared(arr[i], kind)[cut].copy(), range(s, min(s + chunk, len(arr))))


def extract(name, folder, bank1, win, levels, device):
    """{level: {split: (subjects, channels, cells that have a box) in float16}} for every bank subject, and whether
    every number was finite."""
    import torch

    import nets252 as N

    net, kind = N.load(folder, name, device), N.KIND[name]
    at = {level: torch.from_numpy(win.kept[level]).to(device) for level in levels}
    out, finite = {level: {} for level in levels}, True
    for sp in SPLITS:
        path = Path(bank1) / f"{sp}_t1.npy"
        n = len(np.load(path, mmap_mode="r"))
        for i, x in enumerate(windows(path, kind, win.start1, win.size1)):
            for level, m in N.maps(net, kind, torch.from_numpy(x).to(device)).items():
                v = m.flatten(1)[:, at[level]].half()
                finite = finite and bool(torch.isfinite(v).all())
                if i == 0:
                    out[level][sp] = np.empty((n, *v.shape), np.float16)
                out[level][sp][i] = v.cpu().numpy()
    return out, finite


# --- reading ---------------------------------------------------------------------------------------------------------


def components(train, rows):
    """Stage 156's pcs (the training subjects' top 64 components, applied to `rows`), and the share of the training
    subjects' variance they keep. 64 numbers or fewer are read as they are."""
    if train.shape[1] <= COMPONENTS:
        return np.asarray(rows, np.float64), 1.0
    xt = np.asarray(train, np.float32)
    mean = xt.mean(0)
    xt = xt - mean
    vals, vecs = np.linalg.eigh((xt @ xt.T).astype(np.float64))
    order = np.argsort(vals)[::-1][:COMPONENTS]
    basis = (xt.T @ vecs[:, order]) / np.sqrt(np.maximum(vals[order], 1e-12))
    return ((np.asarray(rows, np.float32) - mean) @ basis).astype(np.float64), float(vals[order].sum() / vals.sum())


def read_one(name, train, rows, honest, u, splits):
    """One feature set through the corrected readout: every column of `u` at once."""
    f, kept = components(train, rows)
    out = {"name": name, "kept": kept, "finite": bool(np.isfinite(f).all())}
    if out["finite"]:
        out[DESIGN] = K.corrected_reads(f, honest, u, splits)
    return out


def with_raw_vent(lay, z, cols):
    """The corrected readout's targets with VENT's raw measures beside the own parts (for gate G5): the honest training
    targets and the table, both with those columns appended; and the raw columns' places, targets and weights."""
    raw = K.standardized_cols(z[:, cols])
    honest = [np.column_stack([h, raw[tr]]) for h, (tr, _) in zip(lay.honest, lay.splits)]
    ms = list(range(lay.u.shape[1], lay.u.shape[1] + len(cols)))
    u = np.column_stack([lay.u, raw])
    return honest, u, {"ms": ms, "t": K.standardized_cols(u), "w": u[:, ms].var(0),
                       "hw": [h[:, ms].var(0) for h in honest]}


def raw_read(results, names, splits, raw):
    """The raw VENT read of one family, its box and level chosen on training folds as everywhere."""
    preds, inners = ({c: results[c][DESIGN][i] for c in names} for i in (0, 1))
    p, _ = K.chosen(names, preds, inners, splits, raw["ms"], raw["hw"])
    return K.group_read(raw["t"], p, raw["ms"], raw["w"])


# --- the job ---------------------------------------------------------------------------------------------------------


def score(out, a):
    import torch
    from joblib import Parallel, delayed

    import nets252 as N
    import region_adni as R
    import score179 as S
    import score190 as S90
    import score212 as SC2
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

    cached = json.loads(Path(a.cached235).read_text())
    if "stopped" in cached:
        stop("stage 235's score.json is a stopped report")
    try:
        published = {g: cached["comparisons"][DESIGN]["R223a"][g]["read"] for g in GROUPS}
    except KeyError as e:
        stop(f"stage 235's score.json lacks its pass A comparison R223a ({e})")

    # G4: the networks are the PC's
    device = "cuda" if torch.cuda.is_available() else "cpu"
    parity = json.loads((Path(a.nets) / "parity252.json").read_text())
    import anatomix_network

    if N.sha256(anatomix_network.__file__) != parity["anatomix_network_sha256"]:
        stop("G4: anatomix_network.py differs from the PC's")
    report["networks"] = {"torch": [torch.__version__, parity["torch"]], "gap": {},
                          "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu"}
    for name in ORDER:
        wrong, gap = N.check(a.nets, name, parity, device)
        report["networks"]["gap"][name] = gap
        if wrong:
            stop(f"G4: {wrong}")
    save()
    note("G4 passes: five networks as the PC's (largest difference "
         f"{max(report['networks']['gap'].values()):.1e} of a map's spread)")

    # G3: the 1 mm bank beside the 2 mm one
    if not S90.same_subjects(a.bank1, a.bank):
        stop("G3: the 1 mm and 2 mm banks do not hold the same subjects in the same order")
    try:
        offsets = S90.grid_offsets(a.bank1, a.bank)
    except SystemExit as e:
        stop(f"G3: {e}")
    al = S90.alignment(a.bank1, a.bank, offsets)
    report["offsets"], report["alignment"] = list(offsets), al
    if not S90.aligned(al):
        stop("G3: alignment fails: "
             + "; ".join(f"{v} r {min(x['r']):.4f} (best shifted {max(x['best_shifted']):.4f})" for v, x in al.items()))

    # the boxes, the window and each level's cells
    parcels = np.load(a.parcels)
    labels, domain = parcels[SET], parcels["domain"].astype(bool)
    if (labels[~domain] >= 0).any() or (labels[domain] < 0).any():
        stop("the boxes do not fill the domain")
    named = SC2.parcel_names(SET, labels)
    res1 = json.loads((Path(a.bank1) / "bank_meta.json").read_text())["res"]
    try:
        win = Window(labels, domain, offsets, res1, N.STEP, N.SIDES)
    except ValueError as e:
        stop(f"G3: {e}")
    per_box = {level: [int((o == v).sum()) for v in named.values()] for level, o in win.box.items()}
    report["window"] = {"start_2mm": win.start.tolist(), "size_mm": win.size1.tolist(), "start_1mm": win.start1.tolist(),
                        "boxes": len(named), "cells_per_box": {k: [min(v), int(np.median(v)), max(v)]
                                                               for k, v in per_box.items()}}
    if min(min(v) for v in per_box.values()) == 0:
        stop(f"a box holds no cell at some level: {report['window']['cells_per_box']}")
    save()
    note(f"G3 passes: alignment r {min(min(x['r']) for x in al.values()):.4f}; window {win.size1.tolist()} mm from "
         f"{win.start1.tolist()}; {len(named)} boxes, cells per box {report['window']['cells_per_box']}")

    # G1: subjects, targets and the corrected readout's honest targets
    z, _, _, _ = R.load_work(Path(a.work))
    groups = R.column_groups()
    if a.subjects_from_bank:  # the PC stand-in test only
        subjects, z_re = np.array(list(R.bank_index(a.bank))), z
    else:
        subjects, z_re, _ = S.subjects_156(a)
    if len(subjects) != len(z) or not np.allclose(z_re, z, atol=1e-9):
        stop(f"G1: stage 156's subjects could not be rebuilt ({len(subjects)} against {len(z)} rows)")
    n = len(subjects)
    unique = R.unique_parts(z, groups, a.jobs)
    splits = K.outer_splits(n)
    worst = 0.0
    for g in GROUPS:
        others = [j for j in range(z.shape[1]) if j not in groups[g]]
        worst = max(worst, float(np.abs(K.base_oof(z[:, others], z[:, groups[g]], splits)
                                        - unique[:, groups[g]]).max()))
    report["subjects"], report["base_check"] = int(n), {"max_diff": worst}
    if worst > 1e-9:
        stop(f"G1: the fast base does not reproduce stage 156's own parts (largest difference {worst:.1e})")
    lay = S35.Layout(z, unique, groups, splits)
    honest, u, raw = with_raw_vent(lay, z, groups["VENT"])
    save()
    note(f"G1 passes: {n} subjects; honest targets built")

    where = R.bank_index(a.bank)
    picks = {sp: [(i, where[s][1]) for i, s in enumerate(subjects) if where[s][0] == sp] for sp in SPLITS}
    res, sets = {}, {}

    def rows_of(get):
        """The scored subjects' rows, in stage 156's order, from each split's array."""
        first = get("train")
        x = np.empty((n, first.shape[1]), first.dtype)
        for sp, p in picks.items():
            if p:
                at, r = (np.array(v) for v in zip(*p))
                x[at] = (first if sp == "train" else get(sp))[r]
        return first, x

    def read_all(tag, columns, get):
        """Read every box of one map: `get(split, columns)` gives a box's numbers side by side."""
        names = list(columns)
        for b in range(0, len(names), BATCH):
            tasks = [(f"{tag}|{c}", *rows_of(lambda sp: get(sp, columns[c]))) for c in names[b:b + BATCH]]
            done = Parallel(n_jobs=a.jobs, backend="loky", max_nbytes=None)(
                delayed(read_one)(name, tr, rows, honest, u, splits) for name, tr, rows in tasks)
            bad = [r["name"] for r in done if not r["finite"]]
            if bad:
                stop(f"G5: not finite: {bad[:3]}")
            res.update({r["name"]: r for r in done})
        return [f"{tag}|{c}" for c in names]

    # the bar, and G2
    dom = SC3.masked_voxels(a.bank, domain, "t1")
    flat = labels[domain]
    sets[BAR] = read_all(BAR, {c: np.flatnonzero(flat == v) for c, v in named.items()}, lambda sp, at: dom[sp][:, at])
    del dom
    bar = {g: S35.family(lay, sets[BAR], res, DESIGN, g) for g in GROUPS}
    report["read_check"] = {g: [bar[g][0], published[g]] for g in GROUPS}
    off = max(abs(x - y) for x, y in report["read_check"].values())
    if off > READ_TOL:
        stop("G2: the bar does not reproduce stage 235's: " + ", ".join(
            f"{g} {x:.4f} against {y:.4f}" for g, (x, y) in report["read_check"].items()))
    save()
    note(f"G2 passes: the bar is stage 235's (largest difference {off:.1e}): "
         + ", ".join(f"{g} {bar[g][0]:.3f}" for g in GROUPS))

    # the networks
    for name in ORDER:
        levels = N.LEVELS[N.KIND[name]]
        feats, finite = extract(name, a.nets, a.bank1, win, levels, device)
        if not finite:
            stop(f"G5: {name} gives numbers that are not finite")
        note(f"{name}: features of every bank subject")
        for level in levels:
            at = {c: np.flatnonzero(win.box[level] == v) for c, v in named.items()}
            f = feats.pop(level)
            sets[f"{name} {level}"] = read_all(f"{name}|{level}", at, lambda sp, i: f[sp][:, :, i].reshape(len(f[sp]), -1))
            sets[f"{name} {level} {AVERAGED}"] = read_all(
                f"{name}|{level}|{AVERAGED}", at, lambda sp, i: f[sp][:, :, i].astype(np.float32).mean(2))
            del f
        for tail in ("", f" {AVERAGED}"):  # every level together: the rule's family, and the described averages
            sets[name + tail] = [c for level in levels for c in sets[f"{name} {level}{tail}"]]
        note(f"{name}: {len(levels)} level(s) of {len(named)} boxes read")
        if name in TWIN:
            got = raw_read(res, sets[name], splits, raw)
            report.setdefault("vent_raw", {})[name] = got
            if got < VENT_RAW:
                stop(f"G5: {name}'s best box reads VENT's raw measures at {got:.2f} (needs {VENT_RAW:.2f}): the input is "
                     f"likely wrong")
        save()

    fam = {(s, DESIGN, g): S35.family(lay, members, res, DESIGN, g) for s, members in sets.items() for g in GROUPS}
    report["vent_raw"][BAR] = raw_read(res, sets[BAR], splits, raw)
    report["reads"] = {s: {g: fam[(s, DESIGN, g)][0] for g in GROUPS} for s in sets}
    report["picks"] = {s: {g: dict(Counter(c.split("|", 1)[1] for c in fam[(s, DESIGN, g)][2])) for g in GROUPS}
                       for s in (BAR, *ORDER)}
    report["kept_variance"] = {s: {g: float(np.mean([res[c]["kept"] for c in fam[(s, DESIGN, g)][2]])) for g in GROUPS}
                               for s in (BAR, *ORDER)}

    def compared(tail):
        return {net: {g: {"bar": S35.compare(lay, fam, net + tail, BAR, g, DESIGN, SEED),
                          "twin": S35.compare(lay, fam, net + tail, twin + tail, g, DESIGN, SEED)} for g in GROUPS}
                for net, twin in TWIN.items()}

    report["comparisons"], report["averaged"] = compared(""), compared(f" {AVERAGED}")
    won = verdict(report["comparisons"])
    report["verdict"], report["follows"] = words(won), follows(won)
    save()
    note(f"R252: {report['verdict']}")


# --- the report ------------------------------------------------------------------------------------------------------


def f3(x):
    return f"{x:+.3f}"


def gain(c):
    return f"{f3(c['gain'])} [{f3(c['interval'][0])}, {f3(c['interval'][1])}]"


def rules(path, summary=None):
    rep = json.loads(Path(path).read_text())
    lines = ["== Stage 252, ADNI: frozen features of public pretrained 3D networks, read box by box (T1)"]
    if "networks" in rep:
        x = rep["networks"]
        lines.append(f"-- G4: torch {x['torch'][0]} here, {x['torch'][1]} on the PC, {x['device']}; difference from the PC "
                     + ", ".join(f"{k} {v:.1e}" for k, v in x["gap"].items() if v is not None))
    if "alignment" in rep:
        lines.append("-- G3: alignment r " + ", ".join(f"{v} {min(x['r']):.4f} (best one-voxel shift "
                                                       f"{max(x['best_shifted']):.4f})" for v, x in rep["alignment"].items()))
    if "window" in rep:
        w = rep["window"]
        lines.append(f"-- window {w['size_mm']} mm from {w['start_1mm']}; {w['boxes']} boxes; cells per box (least, median, "
                     f"most): {w['cells_per_box']}")
    if "read_check" in rep:
        lines.append("-- G2: the bar against stage 235: " + ", ".join(f"{g} {x:.4f} / {y:.4f}"
                                                                     for g, (x, y) in rep["read_check"].items()))
    if "vent_raw" in rep:
        lines.append("-- G5: raw VENT reads " + ", ".join(f"{k} {v:.2f}" for k, v in rep["vent_raw"].items()))
    if "stopped" in rep:
        lines.append(f"STOPPED: {rep['stopped']}")
    else:
        lines.append(f"-- {rep['subjects']} subjects; own-part reads" + "".join(f"{g:>8s}" for g in GROUPS))
        lines += [f"   {s:32s}" + "".join(f"{r[g]:+8.3f}" for g in GROUPS) for s, r in rep["reads"].items()]
        for part, title in (("comparisons", "rule R252"), ("averaged", "described, averaged channels")):
            for net in TWIN:
                for g in GROUPS:
                    c = rep[part][net][g]
                    head = title if g in RULE_GROUPS else title.replace("rule R252", "described")
                    lines.append(f"-- {head}, {net} {g}: {f3(c['bar']['read'])}; minus the bar {gain(c['bar'])}; minus its "
                                 f"twin {gain(c['twin'])}" + (f" -> {'better' if better(c) else 'no'}"
                                                              if g in RULE_GROUPS else ""))
        for s, p in rep["picks"].items():
            lines.append(f"-- chosen by {s}: " + "; ".join(
                f"{g} " + ", ".join(f"{c} x{k}" for c, k in p[g].items())
                + f" (64 components keep {rep['kept_variance'][s][g]:.0%})" for g in GROUPS))
        lines.append(f"VERDICT R252 (margin {rep['margin']:g}): {rep['verdict']}; what follows: {rep['follows']}")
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
    for k in ("bank", "bank1", "work", "parcels", "cached235", "nets"):
        p.add_argument(f"--{k}", required=True)
    for k in ("exports156", "ae96", "ae96-untrained", "floors", "stage150", "manifest", "anchors", "freesurfer"):
        p.add_argument(f"--{k}")
    p.add_argument("--jobs", type=int, default=16)
    p.add_argument("--subjects-from-bank", action="store_true", help="PC stand-in test only")
    a = p.parse_args(argv)
    score(a.out, a)


if __name__ == "__main__":
    main()

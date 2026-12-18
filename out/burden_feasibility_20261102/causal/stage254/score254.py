"""Stage 254's scoring (rules in causal/stage254/NOTES.md, written 17 Dec before any code or ADNI result): does the
readout shared since stage 212 understate ADNI's box reads (R254a), and with it repaired, do the middle-sized parcels
around a box add to the box and the whole brain (R254b)?

On stage 227's aligned bank and matched subjects, with stage 235's honest targets, every one of stage 212's 256 boxes is
read by
  O  the old reader (core235.corrected_reads on the box's first 64 components), one box per group (core235.chosen);
  N  the repaired reader (core254.read_chain), one box per measure (core254.chosen), under four arms: B the box's
     block; X the box and the whole brain's first block; P X and the box's 64-, 16- and 4-parcel (stage 234's pyramid);
     Y X and the whole brain's next three blocks.
Rules (T1 own parts of MTL, DGM and VENT; paired intervals over 1,000 subject resamples, seed 254):
  R254a  N on B against O      margin M_A
  R254b  P - X and P - Y       margin M_B
Gates: G1, O reproduces stage 235's corrected T1 and FLAIR box reads within .002; G2, stage 234's own code on its own
targets reproduces its T1 own reads for B, W, X and P within .002 and its pyramid exactly; G3, N held to O's settings
equals O on boxes 214, 028 and 121 within 1e-6; G4, every feature is finite and every arm has the rules' blocks.
Described: FLAIR; the raw measures; lobar thickness and WM hypointensities; each measure; the repair split in two (O1,
the old settings with a box per measure; BG, the new settings with a box per group); the settings chosen.

Reused unchanged: core254 (this stage), core235 (235), score234 (234: pcs, pyramid, read_box), score223 (masked_voxels),
score212 (chosen, read_of, folds_of, parcel_names), score179 (subjects_156), region_adni and crop_gate (156).

    python score254.py OUT.json --old-bank OLD --new-bank NEW --work WORK --parcels PARCELS212.NPZ
        --cached235 S235.json --cached234 S234.json [--exports156 ... --ae96 ... --ae96-untrained ... --floors ...
        --stage150 ... --manifest ... --anchors ... --freesurfer ...] [--jobs 16] [--subjects-from-bank --block 16]
    python score254.py rules OUT.json [--summary TXT]

Everything written to OUT.json is an aggregate over subjects.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

import core235 as K
import core254 as C

STAGE = 254
M_A, M_B = 0.02, 0.02  # NOTES.md "The margins" (17 Dec 19:44, noise254.py): both at the floor
SEED, RESAMPLES = 254, 1000
READ_TOL, SAME_TOL = 0.002, 1e-6  # G1 and G2; G3
RULE_GROUPS = ("MTL", "DGM", "VENT")
READ_GROUPS = ("MTL", "DGM", "VENT", "THICK", "WMH")  # the last two are described
KINDS = ("own", "raw")
SOURCES = (("T1", "t1"), ("FLAIR", "flair"))
SPLITS = ("train", "val", "test")
SET = "GEO256"
SAME_BOXES = ("GEO256_214", "GEO256_028", "GEO256_121")
OLD_BLOCK, BLOCK = 64, 64  # O's components; each of N's blocks
N_ARMS = ("B", "X", "P", "Y")
FAMILIES = ("O", "O1", "BG") + N_ARMS
PAIRS = (("B", "O"), ("BG", "O"), ("O1", "O"), ("X", "B"), ("P", "B"), ("P", "X"), ("P", "Y"), ("Y", "X"))
GRID_END = 0.10  # the rules: N's own grid stops too early if alpha 100 is chosen in more than a tenth of its fits
STAGE234_WIDTHS = {"B": 64, "box": 64, "whole": 64, "ancestor": 16, "arms": 128}


# --- the targets ---------------------------------------------------------------------------------------------------


def measure_keys():
    """One key per column of stage 156's table, in its order: the FreeSurfer code, asym:L/R or lobe:NAME."""
    import region_adni as R

    return [f"asym:{w[0]}/{w[1]}" if k == "asym" else f"lobe:{w}" if k == "lobe" else w
            for items in R.GROUPS.values() for k, w in items]


def base_fit(z, cols, others, splits):
    return K.base_oof(z[:, others], z[:, cols], splits), K.honest_targets(z[:, others], z[:, cols], splits)


class Targets:
    """Every read column, own parts then raw measures: held-out targets u, the fitting rows' training targets per
    outer fold (own parts: stage 235's honest residuals; raw: the measures), centred, and each group's columns and
    weights. Own parts are stage 156's: the base is every column outside the group."""

    def __init__(self, z, groups, splits, jobs=1):
        from joblib import Parallel, delayed

        fits = Parallel(n_jobs=jobs, backend="loky")(
            delayed(base_fit)(z, groups[g], [j for j in range(z.shape[1]) if j not in groups[g]], splits)
            for g in READ_GROUPS)
        read = [j for g in READ_GROUPS for j in groups[g]]
        raw = K.standardized_cols(z[:, read])
        keys = measure_keys()
        self.splits = splits
        self.keys = [keys[j] for j in read]
        self.n_own = len(read)
        self.u = np.hstack([u for u, _ in fits] + [raw])
        self.honest = [np.hstack([h[f] for _, h in fits] + [raw[tr]]) for f, (tr, _) in enumerate(splits)]
        self.centres = [h.mean(0) for h in self.honest]
        self.centred = [h - c for h, c in zip(self.honest, self.centres)]
        self.t = K.standardized_cols(self.u)
        self.ms, at = {}, 0
        for kind in KINDS:
            for g in READ_GROUPS:
                self.ms[(kind, g)] = list(range(at, at + len(groups[g])))
                at += len(groups[g])
        self.w = {k: self.u[:, ms].var(0) for k, ms in self.ms.items()}
        self.hw = {k: K.honest_weights(self.honest, ms) for k, ms in self.ms.items()}

    def back(self, pred):
        """core235.corrected_reads' last step: the fitting rows' centre added back, in standardized-u units."""
        p = pred.copy()
        for (_, te), c in zip(self.splits, self.centres):
            p[te] += c
        mu, sd = self.u.mean(0), self.u.std(0)
        return (p - mu) / np.where(sd > 0, sd, 1.0)


# --- one box ---------------------------------------------------------------------------------------------------------


def read_task(name, kind, payload, tg, block):
    """One box with its chain. "box": (training voxels, rows, whole-domain components, middle blocks); "feats": the
    box's components in place of its voxels. Returns {"name", "bad"} or the reads: O and each N arm as (predictions,
    inner scores), their settings per outer fold and column, and how far N held to O's settings is from O (G3)."""
    import crop_gate as G

    if kind == "box":
        import score234 as S4

        train, rows, whole, middle = payload
        f = S4.pcs(train, rows, max(OLD_BLOCK, block))
    else:
        f, whole, middle = payload
    blocks = [f[:, :block], whole[:, :4 * block], *middle]
    if not (np.isfinite(f).all() and all(np.isfinite(b).all() for b in blocks)):
        return {"name": name, "bad": "not finite"}
    if [b.shape[1] for b in blocks] != [block, 4 * block] + [block] * 3:
        return {"name": name, "bad": f"its blocks are {[b.shape[1] for b in blocks]} wide"}
    later = [whole[:, i * block:(i + 1) * block] for i in (1, 2, 3)]
    out = {"name": name, "reads": {}, "settings": {}}
    po, io = K.corrected_reads(f[:, :OLD_BLOCK], tg.honest, tg.u, tg.splits)
    out["reads"]["O"] = (po, io)
    held = C.read_chain(f[:, :OLD_BLOCK], None, {}, tg.centred, tg.splits, gammas=tuple(G.GRID["gamma"]),
                        alphas=tuple(G.GRID["alpha"]), scalings=("even",))["B"]
    out["same"] = float(np.abs(tg.back(held["pred"]) - po).max())
    out["settings"]["O"] = held["picks"]
    new = C.read_chain(blocks[0], blocks[1][:, :block], {"P": list(middle), "Y": later}, tg.centred, tg.splits)
    for arm in N_ARMS:
        out["reads"][arm] = (tg.back(new[arm]["pred"]), new[arm]["inner"])
        out["settings"][arm] = new[arm]["picks"]
    return out


# --- families, comparisons, verdicts -------------------------------------------------------------------------------


def families(results, tg):
    """{family: {"pred", "boxes"[fold][column] = box name, "settings"[fold][column]}}: O and BG take one box per group
    (core235.chosen, own parts and raw apart); O1 and N's arms a box per column (core254.chosen)."""
    names = [r["name"] for r in results]
    by = {r["name"]: r for r in results}
    out = {}
    for fam in FAMILIES:
        arm = {"O1": "O", "BG": "B"}.get(fam, fam)
        preds, inners = {c: by[c]["reads"][arm][0] for c in names}, {c: by[c]["reads"][arm][1] for c in names}
        if fam in ("O", "BG"):
            p = np.zeros_like(preds[names[0]])
            boxes = [[None] * p.shape[1] for _ in tg.splits]
            for k, ms in tg.ms.items():
                q, picks = K.chosen(names, preds, inners, tg.splits, ms, tg.hw[k])
                p[:, ms] = q[:, ms]
                for f, c in enumerate(picks):
                    for j in ms:
                        boxes[f][j] = c
        else:
            p, picks = C.chosen([preds[c] for c in names], [inners[c] for c in names], tg.splits)
            boxes = [[names[b] for b in row] for row in picks]
        out[fam] = {"pred": p, "boxes": boxes,
                    "settings": [[by[c]["settings"][arm][f][j] for j, c in enumerate(row)] for f, row in enumerate(boxes)]}
    return out


def r254a(d, m=M_A):
    gain, lo, hi = d
    if gain >= m and lo > 0:
        return "understates"
    if gain <= -m and hi < 0:
        return "the repair costs"
    return "reads as much" if hi < m else "unresolved"


def pyramid_verdict(per_group):
    if any(v == "the middle scales add" for v in per_group):
        return "reopened"
    return "closed" if all(v in ("no gain of m", "more of the brain, not scale") for v in per_group) else "not settled"


def verdicts(comp):
    """The rules from the T1 own-part comparisons {"B-O": {group: (gain, low, high)}, ...}."""
    a = {g: r254a(comp["B-O"][g]) for g in RULE_GROUPS}
    b = {g: C.r254b(comp["P-X"][g], comp["P-Y"][g], M_B) for g in RULE_GROUPS}
    out = {"R254a": a, "R254b": b, "pyramid": pyramid_verdict(list(b.values()))}
    out["reading"] = "R254a " + "; ".join(f"{g}: {v}" for g, v in a.items()) + " | R254b " + \
        "; ".join(f"{g}: {v}" for g, v in b.items()) + f" | the pyramid: {out['pyramid']}"
    return out


def settings_report(fam, tg, reads):
    """How the settings were chosen over the rule groups' own parts: the shares at each end of the grid, the scaling and
    the mean weights; and alpha's largest value among the measures that read above .02 alone (smoothing to the mean is
    the right answer where nothing can be read)."""
    import crop_gate as G

    cols = [j for g in RULE_GROUPS for j in tg.ms[("own", g)]]
    out = {}
    for name, f in fam.items():
        gammas, alphas = (G.GRID["gamma"], G.GRID["alpha"]) if name in ("O", "O1") else (C.GAMMAS, C.ALPHAS)
        rows = [(j, row[j]) for row in f["settings"] for j in cols]
        top = [(reads[name][j] > 0.02, s[2] == max(alphas)) for j, s in rows]
        seen = [t for ok, t in top if ok]
        out[name] = {"fits": len(rows), "alpha at its largest": float(np.mean([t for _, t in top])),
                     "the same, measures that read above .02": float(np.mean(seen)) if seen else None,
                     "alpha at its smallest": float(np.mean([s[2] == min(alphas) for _, s in rows])),
                     "gamma at its smallest": float(np.mean([s[1] == min(gammas) for _, s in rows])),
                     "gamma at its largest": float(np.mean([s[1] == max(gammas) for _, s in rows])),
                     "components' own scale kept": float(np.mean([s[0] == "kept" for _, s in rows])),
                     "mean weights (box, whole, extra)": [float(np.mean([s[3][i] for _, s in rows])) for i in range(3)],
                     "extra blocks used": float(np.mean([s[3][2] > 0 for _, s in rows]))}
    return out


def analyse(tasks, tg, jobs, block=BLOCK, sides=None, same_boxes=SAME_BOXES, stop=None, note=print):
    """One source's tasks read: ({family: {"pred", ...}}, the report's parts)."""
    from joblib import Parallel, delayed

    def halt(reason):
        if stop is None:
            raise ValueError(reason)
        stop(reason)

    results = Parallel(n_jobs=jobs, backend="loky", max_nbytes=None)(
        delayed(read_task)(name, kind, payload, tg, block) for name, kind, payload in tasks)
    bad = [f"{r['name']} {r['bad']}" for r in results if "bad" in r]
    if bad:
        halt(f"G4: {bad[0]} ({len(bad)} boxes)")
    part = {"boxes": len(results), "same_as_O": {"boxes": [c for c in same_boxes],
                                                 "max_diff": max(r["same"] for r in results if r["name"] in same_boxes),
                                                 "max_diff_every_box (described)": max(r["same"] for r in results)}}
    if part["same_as_O"]["max_diff"] > SAME_TOL:
        halt(f"G3: N held to O's settings is not O (largest difference {part['same_as_O']['max_diff']:.1e})")
    fam = families(results, tg)
    del results
    note(f"{part['boxes']} boxes read; G3: N held to O's settings equals O within {part['same_as_O']['max_diff']:.1e}")
    part["reads"] = {f: {k: {g: C.group_read(tg.t, v["pred"], tg.ms[(k, g)], tg.w[(k, g)]) for g in READ_GROUPS}
                         for k in KINDS} for f, v in fam.items()}
    each = {f: 1 - ((tg.t - v["pred"]) ** 2).mean(0) / tg.t.var(0) for f, v in fam.items()}
    part["measures (own parts, described)"] = {
        f: {key: {"read": float(each[f][j]), "boxes": [row[j] for row in v["boxes"]],
                  **({"left": sum(sides[row[j]] == "left" for row in v["boxes"]),
                      "right": sum(sides[row[j]] == "right" for row in v["boxes"])} if sides else {})}
            for j, key in enumerate(tg.keys)} for f, v in fam.items()}
    part["settings"] = settings_report(fam, tg, each)
    part["comparisons"] = {k: {f"{x}-{y}": {g: C.paired(tg.t, fam[x]["pred"], fam[y]["pred"], tg.ms[(k, g)],
                                                         tg.w[(k, g)], SEED, RESAMPLES) for g in READ_GROUPS}
                               for x, y in PAIRS} for k in KINDS}
    return part


# --- stage 234 again (G2) --------------------------------------------------------------------------------------------


def stage234_reads(z, groups, keep, boxes, whole, middle, widths, jobs):
    """Stage 234's T1 own reads for B, W, X and P by its own code: its targets (region_adni.unique_parts over every
    subject, then the matched ones), its read_box, score212's choice and read. boxes: {name: (train, rows)}; middle:
    {name: [64-, 16-, 4-parcel components]}."""
    from joblib import Parallel, delayed

    import crop_gate as G
    import region_adni as R
    import score212 as SC2
    import score234 as S4

    unique = R.unique_parts(z, groups, jobs)
    targets, cols, at = [], {}, 0
    for g in RULE_GROUPS:
        targets.append(unique[:, groups[g]])
        cols[g] = (list(range(at, at + len(groups[g]))), unique[:, groups[g]].var(0))
        at += len(groups[g])
    tgt = np.hstack(targets)[keep]
    t = np.column_stack([G.standardized(tgt[:, j].reshape(-1, 1))[:, 0] for j in range(tgt.shape[1])])
    a = widths["ancestor"]
    res = Parallel(n_jobs=jobs, backend="loky", max_nbytes=None)(
        delayed(S4.read_box)(c, tr, ro, tgt, whole[:, :widths["whole"]],
                             [m[:, :a] for m in middle[c]] + [whole[:, :a]],
                             {"B": widths["B"], "W": widths["arms"], "box": widths["box"]})
        for c, (tr, ro) in boxes.items())
    names, folds = [r["name"] for r in res], SC2.folds_of(len(tgt))
    out = {}
    for arm in ("B", "W", "X", "P"):
        preds, inners = {r["name"]: r[arm] for r in res}, {r["name"]: r[f"{arm}_inner"] for r in res}
        out[arm] = {}
        for g, (ms, w) in cols.items():
            p, _ = SC2.chosen(names, preds, inners, folds, ms, w)
            out[arm][g] = SC2.read_of(t, p, ms, w)
    return out


# --- the job --------------------------------------------------------------------------------------------------------


def score(out, a):
    import region_adni as R
    import score179 as S
    import score212 as SC2
    import score223 as SC3
    import score234 as S4

    block = a.block
    report = {"stage": STAGE, "part": "adni", "margins": {"m_a": M_A, "m_b": M_B}, "block": block,
              "grid": {"gamma": list(C.GAMMAS), "alpha": list(C.ALPHAS), "scalings": list(C.SCALINGS),
                       "weights": [list(t) for t in C.TRIPLES]}}
    t_start = time.time()

    def save():
        Path(out).write_text(json.dumps(report, indent=1) + "\n")

    def stop(reason):
        report["stopped"] = reason
        save()
        raise SystemExit(f"stage {STAGE} stops: {reason}")

    def note(text):
        print(f"{text} ({time.time() - t_start:.0f} s)", flush=True)

    if block != BLOCK and not a.subjects_from_bank:
        stop("--block is for the stand-in test only")
    c235, c234 = (json.loads(Path(p).read_text()) for p in (a.cached235, a.cached234))
    for k, rep in ((235, c235), (234, c234)):
        if "stopped" in rep:
            stop(f"stage {k}'s score.json is a stopped report")
    try:
        then235 = {s: {g: c235["reads"]["corrected"]["pass_b"][s][g] for g in RULE_GROUPS} for s, _ in SOURCES}
        then234 = {arm: {g: c234["families"]["T1"][arm]["unique"][g]["read"] for g in RULE_GROUPS}
                   for arm in ("B", "W", "X", "P")}
        widths, levels234, n_then = c234["widths"], c234["pyramid"]["levels"], {c234["subjects"],
                                                                                c235["subjects"]["pass_b"]}
    except KeyError as e:
        stop(f"a cached report lacks its reads ({e})")
    if not a.subjects_from_bank and widths != STAGE234_WIDTHS:
        stop(f"stage 234's report has other widths: {widths}")

    old_ids = {sp: np.load(Path(a.old_bank) / f"{sp}_ids.npy", allow_pickle=True).astype(str) for sp in SPLITS}
    new_ids = {sp: np.load(Path(a.new_bank) / f"{sp}_ids.npy", allow_pickle=True).astype(str) for sp in SPLITS}
    dropped = set(np.concatenate(list(old_ids.values()))) - set(np.concatenate(list(new_ids.values())))
    for sp in SPLITS:
        if list(new_ids[sp]) != [s for s in old_ids[sp] if s not in dropped]:
            stop(f"the new bank's {sp} ids are not the old bank's minus the dropped, in order")
    a.bank = a.old_bank
    z, _, _, _ = R.load_work(Path(a.work))
    groups = R.column_groups()
    if z.shape[1] != len(measure_keys()):
        stop(f"the table has {z.shape[1]} columns, not {len(measure_keys())}")
    if a.subjects_from_bank:  # the PC stand-in test only
        subjects, z_re = np.array(list(R.bank_index(a.old_bank))), z
    else:
        subjects, z_re, _ = S.subjects_156(a)
    if len(subjects) != len(z) or not np.allclose(z_re, z, atol=1e-9):
        stop(f"stage 156's subjects could not be rebuilt ({len(subjects)} against {len(z)} rows)")
    keep = np.array([s not in dropped for s in subjects])
    subj, zb = subjects[keep], z[keep]
    report["subjects"] = int(len(subj))
    if n_then != {len(subj)}:
        stop(f"{len(subj)} matched subjects, stages 234 and 235 read {sorted(n_then)}")

    parcels = np.load(a.parcels)
    labels, domain = parcels[SET], parcels["domain"].astype(bool)
    flat = labels[domain]
    named = SC2.parcel_names(SET, labels)
    try:
        values, levels = S4.pyramid(labels, domain)
    except ValueError as e:
        stop(f"the pyramid: {e}")
    box_of = np.searchsorted(values, flat)
    report["pyramid"] = {"levels": S4.describe(levels, box_of, domain)}
    if report["pyramid"]["levels"] != levels234:
        stop("G2: the pyramid is not stage 234's")
    xyz = np.argwhere(domain)
    mid = xyz[:, 0].mean()
    centre = {c: xyz[flat == v][:, 0].mean() - mid for c, v in named.items()}
    sides = {c: "left" if x < -3 else "right" if x > 3 else "middle" for c, x in centre.items()}
    save()
    note(f"{len(subj)} matched subjects; the pyramid is stage 234's")

    tg = Targets(zb, groups, K.outer_splits(len(zb)), a.jobs)
    report["base_r2 (own parts' bases, described)"] = {
        g: float((1 - tg.u[:, tg.ms[("own", g)]].var(0)).mean()) for g in READ_GROUPS}
    note("targets built: own parts and raw measures")
    where = R.bank_index(a.new_bank)
    for source, key in SOURCES:
        dom = SC3.masked_voxels(a.new_bank, domain, key)
        rows = np.stack([dom[where[s][0]][where[s][1]] for s in subj])
        train = dom["train"]
        del dom
        whole = S4.pcs(train, rows, 4 * block)
        of = {k: [S4.pcs(train[:, levels[k][box_of] == p], rows[:, levels[k][box_of] == p], max(block, OLD_BLOCK))
                  for p in range(k)] for k in S4.LEVELS}
        middle = {c: [of[k][levels[k][int(np.searchsorted(values, v))]] for k in S4.LEVELS] for c, v in named.items()}
        boxes = {c: (train[:, flat == v], rows[:, flat == v]) for c, v in named.items()}
        if source == "T1":  # G2
            again = stage234_reads(z, groups, keep, boxes, whole, middle, widths, a.jobs)
            worst = max(((f"{arm} {g}", abs(again[arm][g] - then234[arm][g])) for arm in again for g in RULE_GROUPS),
                        key=lambda x: x[1])
            report["g2"] = {"reads": 4 * len(RULE_GROUPS), "max_diff": worst[1], "worst": worst[0]}
            if worst[1] > READ_TOL:
                stop(f"G2: stage 234's reads are not reproduced (largest difference {worst[1]:.4f}, {worst[0]})")
            note(f"G2: stage 234's T1 own reads reproduced within {worst[1]:.1e}")
        tasks = [(c, "box", (tr, ro, whole, [m[:, :block] for m in middle[c]])) for c, (tr, ro) in boxes.items()]
        del train, rows, of, middle, boxes
        part = analyse(tasks, tg, a.jobs, block, sides, stop=stop, note=lambda x, s=source: note(f"{s}: {x}"))
        del tasks
        worst = max(((f"{source} {g}", abs(part["reads"]["O"]["own"][g] - then235[source][g])) for g in RULE_GROUPS),
                    key=lambda x: x[1])
        report.setdefault("g1", {})[source] = {"max_diff": worst[1], "worst": worst[0]}
        if worst[1] > READ_TOL:
            for s, _ in SOURCES:
                report.pop(s, None)  # a failed gate leaves no reads
            stop(f"G1: O does not reproduce stage 235's reads (largest difference {worst[1]:.4f}, {worst[0]})")
        report[source] = part
        save()
        note(f"{source}: G1, O reproduces stage 235 within {worst[1]:.1e}")
    ends = {arm: report["T1"]["settings"][arm]["alpha at its largest"] for arm in N_ARMS}
    report["N's own grid stops too early"] = {"arms": [arm for arm, x in ends.items() if x > GRID_END], "line": GRID_END}
    report["rules"] = verdicts(report["T1"]["comparisons"]["own"])
    report["seconds"] = time.time() - t_start
    if "_S_" in json.dumps(report):
        stop("an ID-like string in the report")
    save()
    note(f"stage {STAGE}: {report['rules']['reading']}")


# --- the rules -------------------------------------------------------------------------------------------------------


def fmt(d):
    return f"{d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]"


def rules(path, summary=None):
    rep = json.loads(Path(path).read_text())
    if "stopped" in rep:
        text = f"== Stage {STAGE}: stopped: {rep['stopped']}\n"
    else:
        lines = [f"== Stage {STAGE}, ADNI: the old reader (O) against the repaired one (N), and a box with its middle "
                 f"parcels; {rep['subjects']} subjects; margins {rep['margins']['m_a']:.3f} and {rep['margins']['m_b']:.3f}",
                 "-- gates: G1 " + ", ".join(f"{s} {v['max_diff']:.1e}" for s, v in rep["g1"].items())
                 + f"; G2 {rep['g2']['max_diff']:.1e} and the same pyramid; G3 "
                 + ", ".join(f"{s} {rep[s]['same_as_O']['max_diff']:.1e}" for s, _ in SOURCES) + "; G4 passed"]
        for s, _ in SOURCES:
            for k in KINDS:
                lines.append(f"-- {s} {k} reads ({'/'.join(READ_GROUPS)}): " + "; ".join(
                    f"{f} " + "/".join(f"{rep[s]['reads'][f][k][g]:.3f}" for g in READ_GROUPS) for f in FAMILIES))
                for pair, v in rep[s]["comparisons"][k].items():
                    lines.append(f"   {s} {k} {pair:5s} " + ", ".join(f"{g} {fmt(v[g])}" for g in READ_GROUPS))
            for f, v in rep[s]["settings"].items():
                seen = v["the same, measures that read above .02"]
                lines.append(f"   {s} settings {f}: alpha largest {v['alpha at its largest']:.2f} (measures read above "
                             f".02: {'none' if seen is None else format(seen, '.2f')}), smallest {v['alpha at its smallest']:.2f}; "
                             f"gamma smallest {v['gamma at its smallest']:.2f}, largest {v['gamma at its largest']:.2f}; kept "
                             f"{v['components' + chr(39) + ' own scale kept']:.2f}; weights "
                             + "/".join(f"{x:.2f}" for x in v["mean weights (box, whole, extra)"]))
        for key in rep["T1"]["measures (own parts, described)"]["O"]:
            m = {f: rep["T1"]["measures (own parts, described)"][f][key] for f in ("O", "B", "X", "P", "Y")}
            lines.append(f"   T1 own {key}: " + ", ".join(f"{f} {v['read']:.3f}" for f, v in m.items())
                         + f"; folds with a left/right box: O {m['O']['left']}/{m['O']['right']}, B {m['B']['left']}/{m['B']['right']}")
        short = rep["N's own grid stops too early"]["arms"]
        lines.append("-- N's own grid: " + (f"alpha 100 in more than a tenth of the fits for {', '.join(short)}; read the "
                                            "rules with that beside them" if short else "not at its end"))
        r, comp = rep["rules"], rep["T1"]["comparisons"]["own"]
        for g in RULE_GROUPS:
            lines.append(f"rule R254a {g}: N - O {fmt(comp['B-O'][g])} -> {r['R254a'][g]}")
        for g in RULE_GROUPS:
            lines.append(f"rule R254b {g}: P - X {fmt(comp['P-X'][g])}; P - Y {fmt(comp['P-Y'][g])} -> {r['R254b'][g]}")
        lines.append("READING: " + r["reading"])
        text = "\n".join(lines) + "\n"
    if summary:
        Path(summary).write_text(text)
    print(text, end="")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "rules":
        p = argparse.ArgumentParser()
        p.add_argument("cmd")
        p.add_argument("path")
        p.add_argument("--summary")
        a = p.parse_args(argv)
        return rules(a.path, a.summary)
    p = argparse.ArgumentParser()
    p.add_argument("out")
    for opt in ("old-bank", "new-bank", "work", "parcels", "cached235", "cached234"):
        p.add_argument(f"--{opt}", required=True)
    for opt in ("exports156", "ae96", "ae96-untrained", "floors", "stage150", "manifest", "anchors", "freesurfer"):
        p.add_argument(f"--{opt}")
    p.add_argument("--jobs", type=int, default=16)
    p.add_argument("--block", type=int, default=BLOCK)
    p.add_argument("--subjects-from-bank", action="store_true")
    a = p.parse_args(argv)
    score(a.out, a)


if __name__ == "__main__":
    main()

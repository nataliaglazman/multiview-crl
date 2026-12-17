"""Stage 241's scoring (rules in causal/stage241/NOTES.md, written 16 Dec before any code or result): how much of the
low ADNI own-part reads comes from how own parts are defined and read?

On stage 227's aligned bank and matched subjects (stage 235's pass B), each representation is read under six cells:
three definitions of an own part (A: every column outside the group, stage 156's; N: A without the near-copies; G:
GLOBAL's four columns) times two reads (U: stage 235's corrected read; C: every feature first minus its least-squares
prediction from the definition's base columns, fitted per outer fold on the fitting rows). The raw measures are read
beside them (U, and C under each definition's base). C is noise241.reads, the noise check's own code.

Representations: B, each box's first 64 components (stage 227's reader); WB, the whole domain's first 64 (stage 234's);
X, B and WB side by side (stage 234's arm X); for T1 and aligned FLAIR. Described: stage 218's 160,000-step per-box
codes, T1 and FLAIR views, three seeds. A box set is read through the box chosen per outer fold on training folds
(core235.chosen).

Rules (T1, own parts of MTL and DGM, paired intervals over 1,000 subject resamples, seed 241):
  R241a  B(N,U) - B(A,U)   margin M_AB
  R241b  B(A,C) - B(A,U)   margin M_AB
  R241c  X(A,C) - B(A,C)   margin M_C ("closed" when the interval's upper end is under M_C)
Gates: G1, B under (A,U) reproduces stage 235's pass-B corrected T1 and FLAIR box reads within .002; G2, the base
columns of N and G are the rules' lists, checked by measure key.

Reused unchanged: noise241 (this stage: reads, residualized), core235 (stage 235), and through them stages 156
(region_adni, crop_gate), 179 (subjects_156), 212 (parcel_names, read_of), 218 (load_view) and 223 (masked_voxels).

    python score241.py OUT.json --old-bank OLD --new-bank NEW --work WORK --parcels PARCELS212.NPZ
        --exports160k DIR --cached235 S235.json [--exports156 ... --ae96 ... --ae96-untrained ... --floors ...
        --stage150 ... --manifest ... --anchors ... --freesurfer ...] [--jobs 16] [--subjects-from-bank]
    python score241.py rules OUT.json [--summary TXT]

Everything written to OUT.json is an aggregate over subjects.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

import core235 as K
import noise241 as NZ

STAGE = 241
M_AB, M_C = 0.02, 0.02  # NOTES.md "The margin" (16 Dec 22:37, noise241.py, amendment A1): both at the floor
NULL_MEAN_C = -0.014  # the noise check's mean X - B under (A, C): X's width cost (NOTES.md's caveat on R241c)
DESCRIBE_MARGIN = 0.02  # stages 223, 227 and 235's margin, for the described re-calls
SEED, RESAMPLES = 241, 1000
G1_TOL = 0.002
READ_GROUPS = ("VENT", "MTL", "DGM")
RULE_GROUPS = ("MTL", "DGM")
DEFS = ("A", "N", "G")
SEEDS = (42, 1, 2)
SPLITS = ("train", "val", "test")
SET = "GEO256"
SOURCES = (("T1", "t1"), ("FLAIR", "flair"))
GLOBAL_KEYS = ("ST10CV", "ST154SV", "ST155SV", "ST152SV")
NEAR_COPIES = {  # NOTES.md, "Three definitions of an own part": N = A minus these
    "MTL": ("ST30SV", "ST89SV", "asym:ST29SV/ST88SV"),
    "DGM": ("ST37SV", "ST96SV", "ST127SV", "asym:ST37SV/ST96SV"),
    "VENT": ("ST29SV", "ST88SV", "ST12SV", "ST71SV", "ST61SV", "ST120SV", "ST16SV", "ST75SV", "asym:ST29SV/ST88SV",
             "asym:ST37SV/ST96SV"),
}
NAMED = {"MTL": {"hippocampus": ("ST29SV", "ST88SV"), "amygdala": ("ST12SV", "ST71SV")},
         "DGM": {"thalamus": ("ST61SV", "ST120SV"), "caudate": ("ST16SV", "ST75SV")}}
OWN = [("own", d, r) for d in DEFS for r in ("U", "C")]
CELLS = OWN + [("raw", "-", "U")] + [("raw", d, "C") for d in DEFS]
RULES = (("R241a", ("B", ("own", "N", "U")), ("B", ("own", "A", "U")), M_AB,
          {"above": "near-copies cost reads", "below": "near-copies help reads", "level": "no different"}),
         ("R241b", ("B", ("own", "A", "C")), ("B", ("own", "A", "U")), M_AB,
          {"above": "the current read understates", "below": "it overstates", "level": "no different"}),
         ("R241c", ("X", ("own", "A", "C")), ("B", ("own", "A", "C")), M_C, None))


def cell_name(cell):
    kind, d, r = cell
    return f"{kind} {r}" if d == "-" else f"{kind} {d}{r}"


# --- the table: measure keys, bases (G2) and targets ---------------------------------------------------------------


def measure_keys():
    """One key per column of stage 156's table, in its order: the FreeSurfer code, asym:L/R or lobe:NAME."""
    import region_adni as R

    keys = []
    for _, items in R.GROUPS.items():
        for kind, what in items:
            keys.append(f"asym:{what[0]}/{what[1]}" if kind == "asym" else f"lobe:{what}" if kind == "lobe" else what)
    return keys


def bases(groups, keys):
    """{definition: {group: base columns}} for the read groups, and G2's check by key; ValueError if a key is missing
    or repeated, or a definition's columns are not the rules' lists."""
    where = {}
    for j, k in enumerate(keys):
        if k in where:
            raise ValueError(f"the key {k} names two columns")
        where[k] = j
    for k in set(GLOBAL_KEYS) | {c for v in NEAR_COPIES.values() for c in v}:
        if k not in where:
            raise ValueError(f"the table has no column {k}")
    out = {d: {} for d in DEFS}
    for g in READ_GROUPS:
        a = [j for j in range(len(keys)) if j not in groups[g]]
        out["A"][g] = a
        out["N"][g] = [j for j in a if keys[j] not in NEAR_COPIES[g]]
        out["G"][g] = [where[k] for k in GLOBAL_KEYS]
        if len(a) - len(out["N"][g]) != len(NEAR_COPIES[g]):
            raise ValueError(f"N for {g} removes {len(a) - len(out['N'][g])} columns, not {len(NEAR_COPIES[g])}")
    if sorted(out["G"]["MTL"]) != sorted(groups["GLOBAL"]):
        raise ValueError("G's columns are not GLOBAL's")
    return out


def check_g2(base, keys, groups):
    """G2 as written: N's removed keys and G's keys, per group, read back by key."""
    out = {}
    for g in READ_GROUPS:
        removed = sorted(keys[j] for j in set(base["A"][g]) - set(base["N"][g]))
        out[g] = {"N_removes": removed, "G": [keys[j] for j in base["G"][g]],
                  "A_columns": len(base["A"][g]), "N_columns": len(base["N"][g])}
        if removed != sorted(NEAR_COPIES[g]) or out[g]["G"] != list(GLOBAL_KEYS):
            raise ValueError(f"G2: {g}'s bases are not the rules' lists")
        if set(base["A"][g]) & set(groups[g]):
            raise ValueError(f"G2: {g}'s base holds its own columns")
    return out


def base_fit(z, cols, base_cols, splits):
    """One definition's own parts of one group: (held-out own parts, honest training targets per fold)."""
    return K.base_oof(z[:, base_cols], z[:, cols], splits), K.honest_targets(z[:, base_cols], z[:, cols], splits)


class Targets:
    """Per definition, the read groups' own parts (26 columns: VENT, MTL, DGM) held out and their honest training
    targets per outer fold (stage 235's corrected design, under that definition's base); the raw measures beside
    them; and the base columns C residualizes on."""

    def __init__(self, z, groups, base, splits, jobs=1):
        from joblib import Parallel, delayed

        self.splits = splits
        self.cols = [j for g in READ_GROUPS for j in groups[g]]
        self.ms, j = {}, 0
        for g in READ_GROUPS:
            self.ms[g] = list(range(j, j + len(groups[g])))
            j += len(groups[g])
        n, w = len(z), len(self.cols)
        jobs_list = [(d, g) for d in DEFS for g in READ_GROUPS]
        fits = Parallel(n_jobs=jobs, backend="loky")(
            delayed(base_fit)(z, groups[g], base[d][g], splits) for d, g in jobs_list)
        self.blocks = {}
        for d in DEFS:
            u = np.zeros((n, w))
            hon = [np.zeros((len(tr), w)) for tr, _ in splits]
            for (dd, g), (ug, hg) in zip(jobs_list, fits):
                if dd == d:
                    u[:, self.ms[g]] = ug
                    for f, h in enumerate(hg):
                        hon[f][:, self.ms[g]] = h
            self.blocks[d] = (u, hon)
        raw = K.standardized_cols(z[:, self.cols])
        self.blocks["raw"] = (raw, [raw[tr] for tr, _ in splits])
        self.t = {b: K.standardized_cols(u) for b, (u, _) in self.blocks.items()}
        # C's bases: one per (definition, groups sharing it); G's is the same for every group
        self.cells = {d: [] for d in DEFS}
        for d in DEFS:
            seen = {}
            for g in READ_GROUPS:
                seen.setdefault(tuple(base[d][g]), []).append(g)
            for bc, gs in seen.items():
                self.cells[d].append((gs, z[:, list(bc)]))

    def block(self, cell):
        return "raw" if cell[0] == "raw" else cell[1]

    def weights(self, cell, g):
        return self.blocks[self.block(cell)][0][:, self.ms[g]].var(0)


def read_cells(f, tg):
    """Every cell's out-of-fold predictions (26 columns, standardized-target units) and inner scores for features f."""
    n, w, folds = len(f), len(tg.cols), len(tg.splits)
    out = {}
    names = list(DEFS) + ["raw"]
    u = np.hstack([tg.blocks[b][0] for b in names])
    hon = [np.hstack([tg.blocks[b][1][i] for b in names]) for i in range(folds)]
    p, inn = NZ.reads(f, hon, u, tg.splits)
    for i, b in enumerate(names):
        cell = ("raw", "-", "U") if b == "raw" else ("own", b, "U")
        out[cell] = (p[:, i * w:(i + 1) * w], inn[:, i * w:(i + 1) * w])
    for d in DEFS:
        po, io = np.zeros((n, w)), np.zeros((folds, w))
        pr, ir = np.zeros((n, w)), np.zeros((folds, w))
        for gs, base_x in tg.cells[d]:
            cols = [j for g in gs for j in tg.ms[g]]
            k = len(cols)
            u = np.hstack([tg.blocks[d][0][:, cols], tg.blocks["raw"][0][:, cols]])
            hon = [np.hstack([tg.blocks[d][1][i][:, cols], tg.blocks["raw"][1][i][:, cols]]) for i in range(folds)]
            p, inn = NZ.reads(f, hon, u, tg.splits, base_x)
            po[:, cols], io[:, cols] = p[:, :k], inn[:, :k]
            pr[:, cols], ir[:, cols] = p[:, k:], inn[:, k:]
        out[("own", d, "C")] = (po, io)
        out[("raw", d, "C")] = (pr, ir)
    return out


def read_task(name, kind, payload, tg):
    """One task: "box" (training voxels, rows, whole-domain components): B = the box's 64 components, and X = B with
    the whole domain's; "pair" (features, whole): the same from given features; "feats" (features): one
    representation. Returns {member name: cells} (X under name's prefix + "X")."""
    import region_adni as R

    if kind == "box":
        train, rows, whole = payload
        kind, payload = "pair", (R.pcs(train, rows), whole)
    if kind == "pair":
        f, whole = payload
        prefix, box = name.split("|", 1)
        x = np.hstack([f, whole])
        if not (np.isfinite(f).all() and np.isfinite(x).all()):
            return {"bad": name}
        return {name: read_cells(f, tg), f"{prefix}X|{box}": read_cells(x, tg)}
    if not np.isfinite(payload).all():
        return {"bad": name}
    return {name: read_cells(payload, tg)}


# --- families, comparisons, verdicts -------------------------------------------------------------------------------


def family(tg, members, res, cell, g):
    """A set's read of group g under `cell`, the member chosen per outer fold on training folds (a one-member set is
    read as it is): {"read", "pred", "picks", "t", "w"}."""
    ms = tg.ms[g]
    b = tg.block(cell)
    preds = {c: res[c][cell][0] for c in members}
    if len(members) == 1:
        p, picks = preds[members[0]], list(members)
    else:
        inners = {c: res[c][cell][1] for c in members}
        p, picks = K.chosen(members, preds, inners, tg.splits, ms, K.honest_weights(tg.blocks[b][1], ms))
    w = tg.weights(cell, g)
    return {"read": K.group_read(tg.t[b], p, ms, w), "pred": p, "picks": picks, "t": tg.t[b], "w": w}


def compare(tg, fam, x, y, g, idx):
    """x's read minus y's (each a (set, cell) key into fam), with the paired 95% interval over the resamples idx."""
    fx, fy = fam[x + (g,)], fam[y + (g,)]
    ms = tg.ms[g]
    draws = [K.group_read(fx["t"], fx["pred"], ms, fx["w"], i) - K.group_read(fy["t"], fy["pred"], ms, fy["w"], i)
             for i in idx]
    return {"read": fx["read"], "against_read": fy["read"], "gain": fx["read"] - fy["read"],
            "interval": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]}


def verdict(rule, d, m, words):
    """A rule's verdict from its comparison d (NOTES.md): R241a and R241b gain (>= m, interval above zero), lose
    (<= -m, interval below zero) or neither; R241c gains, is closed (interval's upper end under m) or unresolved."""
    if words is not None:
        c = K.call(d["gain"], d["interval"], m)
        return c, words[c]
    if d["gain"] >= m and d["interval"][0] > 0:
        return "above", "the whole brain still adds"
    if d["interval"][1] < m:
        return "closed", "closed"
    return "unresolved", "unresolved"


def rule_verdicts(comp):
    """{"R241a MTL": {..., "call", "verdict"}, ...} from {rule: {group: comparison}}."""
    out = {}
    for rule, _, _, m, words in RULES:
        for g in RULE_GROUPS:
            d = comp[rule][g]
            c, v = verdict(rule, d, m, words)
            out[f"{rule} {g}"] = {**d, "margin": m, "call": c, "verdict": v}
    return out


def reading(v):
    return "; ".join(f"{k}: {x['verdict']}" for k, x in v.items())


def base_r2(tg, keys, groups):
    """Each definition's base R2 per group (mean over columns, and weighted by the own parts' variances), per named
    column, and the share left as own part."""
    out = {}
    key_of = [keys[j] for j in tg.cols]
    for d in DEFS:
        u = tg.blocks[d][0]
        r2 = 1 - u.var(0)  # u is the standardized measure minus its base prediction
        per = {}
        for g in READ_GROUPS:
            ms = tg.ms[g]
            w = u[:, ms].var(0)
            per[g] = {"mean": float(r2[ms].mean()), "weighted": float(np.sum(w * r2[ms]) / np.sum(w)),
                      "left_mean": float(1 - r2[ms].mean())}
            for name, pair in NAMED.get(g, {}).items():
                per[g][name] = {k: float(r2[key_of.index(k)]) for k in pair}
        out[d] = per
    return out


# --- the analysis (arrays in, report parts out) --------------------------------------------------------------------


def analyse(z, groups, keys, tasks, sets, jobs, note=print, cached_reads=None, stop=None):
    """Targets, reads, families, comparisons and verdicts from z (the matched subjects' table) and the tasks
    (name, kind, payload); sets: {set name: members}. Set names are "SOURCE REP" (REP B, X or WB) or a code's tag.
    cached_reads: stage 235's pass-B corrected reads, for G1. Returns the report's parts."""
    from joblib import Parallel, delayed

    def halt(reason):
        if stop is None:
            raise ValueError(reason)
        stop(reason)

    t0 = time.time()
    part = {}
    try:
        base = bases(groups, keys)
        part["g2"] = check_g2(base, keys, groups)
    except ValueError as e:
        halt(str(e))
    splits = K.outer_splits(len(z))
    tg = Targets(z, groups, base, splits, jobs)
    part["base_r2"] = base_r2(tg, keys, groups)
    note(f"targets under A, N and G built for {len(z)} subjects ({time.time() - t0:.0f} s)")
    out = Parallel(n_jobs=jobs, backend="loky", max_nbytes=None)(
        delayed(read_task)(name, kind, payload, tg) for name, kind, payload in tasks)
    res = {}
    for r in out:
        if "bad" in r:
            halt(f"not finite: {r['bad']}")
        res.update(r)
    del out
    note(f"{len(res)} representations read under {len(CELLS)} cells ({time.time() - t0:.0f} s)")
    fam = {(s, cell, g): family(tg, members, res, cell, g)
           for s, members in sets.items() for cell in CELLS for g in READ_GROUPS}
    del res
    part["reads"] = {s: {cell_name(c): {g: fam[(s, c, g)]["read"] for g in READ_GROUPS} for c in CELLS} for s in sets}
    part["picks"] = {s: {cell_name(c): {g: fam[(s, c, g)]["picks"] for g in RULE_GROUPS} for c in OWN}
                     for s, members in sets.items() if len(members) > 1}

    if cached_reads is not None:  # G1
        au = ("own", "A", "U")
        checks = [(f"{src} B {g}", fam[(f"{src} B", au, g)]["read"], cached_reads[src][g])
                  for src, _ in SOURCES for g in READ_GROUPS]
        worst = max(checks, key=lambda c: abs(c[1] - c[2]))
        part["g1"] = {"reads": len(checks), "max_diff": abs(worst[1] - worst[2]), "worst": worst[0]}
        codes = [(f"s{s}{x} {g}", fam[(f"s{s}{x}", au, g)]["read"], cached_reads[f"s{s}{x}"][g])
                 for s in SEEDS for x in ("", "_flair") for g in READ_GROUPS if f"s{s}{x}" in sets]
        if codes:
            cw = max(codes, key=lambda c: abs(c[1] - c[2]))
            part["codes_check (described)"] = {"reads": len(codes), "max_diff": abs(cw[1] - cw[2]), "worst": cw[0]}
        if abs(worst[1] - worst[2]) > G1_TOL:
            halt(f"G1: B under (A, U) does not reproduce stage 235's pass-B reads (largest difference "
                 f"{abs(worst[1] - worst[2]):.4f}, {worst[0]})")
        note(f"G1: B under (A, U) reproduces stage 235 within {part['g1']['max_diff']:.1e}")

    rng = np.random.default_rng(SEED)
    idx = [rng.integers(0, len(z), len(z)) for _ in range(RESAMPLES)]
    comp = {rule: {g: compare(tg, fam, ("T1 " + x[0], x[1]), ("T1 " + y[0], y[1]), g, idx) for g in RULE_GROUPS}
            for rule, x, y, _, _ in RULES}
    part["rules"] = rule_verdicts(comp)
    part["reading"] = reading(part["rules"])

    described = {}
    for src, _ in SOURCES:
        if f"{src} B" not in sets:
            continue
        pairs = {"N - A, U": (("B", ("own", "N", "U")), ("B", ("own", "A", "U"))),
                 "N - A, C": (("B", ("own", "N", "C")), ("B", ("own", "A", "C"))),
                 "G - A, U": (("B", ("own", "G", "U")), ("B", ("own", "A", "U"))),
                 "G - A, C": (("B", ("own", "G", "C")), ("B", ("own", "A", "C"))),
                 "raw C(A) - raw U": (("B", ("raw", "A", "C")), ("B", ("raw", "-", "U")))}
        for d in DEFS:
            pairs[f"C - U, {d}"] = (("B", ("own", d, "C")), ("B", ("own", d, "U")))
        for c in CELLS:
            pairs[f"X - B, {cell_name(c)}"] = (("X", c), ("B", c))
            pairs[f"WB - B, {cell_name(c)}"] = (("WB", c), ("B", c))
        described[src] = {k: {g: compare(tg, fam, (f"{src} {x[0]}", x[1]), (f"{src} {y[0]}", y[1]), g, idx)
                              for g in READ_GROUPS} for k, (x, y) in pairs.items()}
    part["described"] = described

    # the comparisons stages 223, 227 and 235 ruled on, in every own-part cell, called at their margin
    earlier = {}
    pairs = [("T1 box - FLAIR box", "T1 B", "FLAIR B")]
    pairs += [(f"code s{s} - FLAIR box", f"s{s}", "FLAIR B") for s in SEEDS if f"s{s}" in sets]
    pairs += [(f"code s{s} - T1 box", f"s{s}", "T1 B") for s in SEEDS if f"s{s}" in sets]
    if "T1 B" in sets and "FLAIR B" in sets:
        for label, x, y in pairs:
            earlier[label] = {}
            for g in RULE_GROUPS:
                calls = {}
                for c in OWN:
                    d = compare(tg, fam, (x, c), (y, c), g, idx)
                    calls[cell_name(c)] = {**d, "call": K.call(d["gain"], d["interval"], DESCRIBE_MARGIN)}
                ref = calls[cell_name(("own", "A", "U"))]["call"]
                for v in calls.values():
                    v["same_as_AU"] = v["call"] == ref
                earlier[label][g] = calls
    part["earlier_comparisons (described)"] = earlier
    note(f"comparisons and verdicts ({time.time() - t0:.0f} s)")
    return part


# --- the job --------------------------------------------------------------------------------------------------------


def score(out, a):
    import region_adni as R
    import score179 as S
    import score212 as SC2
    import score218 as S8
    import score223 as SC

    report = {"stage": STAGE, "part": "adni", "margins": {"m_ab": M_AB, "m_c": M_C}, "null_mean_c": NULL_MEAN_C,
              "cells": [cell_name(c) for c in CELLS], "near_copies": NEAR_COPIES, "global": list(GLOBAL_KEYS)}
    t_start = time.time()

    def save():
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
        cached_reads = cached["reads"]["corrected"]["pass_b"]
        n235 = cached["subjects"]["pass_b"]
    except KeyError as e:
        stop(f"stage 235's score.json lacks its pass-B corrected reads ({e})")

    old_ids = {sp: np.load(Path(a.old_bank) / f"{sp}_ids.npy", allow_pickle=True).astype(str) for sp in SPLITS}
    new_ids = {sp: np.load(Path(a.new_bank) / f"{sp}_ids.npy", allow_pickle=True).astype(str) for sp in SPLITS}
    dropped = set(np.concatenate(list(old_ids.values()))) - set(np.concatenate(list(new_ids.values())))
    for sp in SPLITS:
        if list(new_ids[sp]) != [s for s in old_ids[sp] if s not in dropped]:
            stop(f"the new bank's {sp} ids are not the old bank's minus the dropped, in order")
    a.bank = a.old_bank
    z, _, _, _ = R.load_work(Path(a.work))
    groups = R.column_groups()
    keys = measure_keys()
    if z.shape[1] != len(keys):
        stop(f"the table has {z.shape[1]} columns, not {len(keys)}")
    if a.subjects_from_bank:  # the PC stand-in test only
        subjects, z_re = np.array(list(R.bank_index(a.old_bank))), z
    else:
        subjects, z_re, _ = S.subjects_156(a)
    if len(subjects) != len(z) or not np.allclose(z_re, z, atol=1e-9):
        stop(f"stage 156's subjects could not be rebuilt ({len(subjects)} against {len(z)} rows)")
    keep = np.array([s not in dropped for s in subjects])
    subj, zb = subjects[keep], z[keep]
    n = len(subj)
    report["subjects"] = int(n)
    if n != n235:
        stop(f"{n} matched subjects, stage 235 read {n235}")
    save()
    note(f"{n} matched subjects (stage 235's pass B)")

    parcels = np.load(a.parcels)
    labels, domain = parcels[SET], parcels["domain"].astype(bool)
    named = SC2.parcel_names(SET, labels)
    names = list(named)
    flat = labels[domain]
    where_old, where_new = R.bank_index(a.old_bank), R.bank_index(a.new_bank)

    tasks, sets = [], {}
    for src, key in SOURCES:
        dom = SC.masked_voxels(a.new_bank, domain, key)
        rows = np.stack([dom[where_new[s][0]][where_new[s][1]] for s in subj])
        train = dom["train"]
        del dom
        whole = R.pcs(train, rows)
        if not np.isfinite(whole).all():
            stop(f"the whole domain's {src} components are not finite")
        tasks += [(f"{src}|{c}", "box", (train[:, np.flatnonzero(flat == v)], rows[:, np.flatnonzero(flat == v)], whole))
                  for c, v in named.items()]
        tasks.append((f"{src}WB|whole", "feats", whole))
        sets[f"{src} B"] = [f"{src}|{c}" for c in names]
        sets[f"{src} X"] = [f"{src}X|{c}" for c in names]
        sets[f"{src} WB"] = [f"{src}WB|whole"]
        del train, rows
    for s in SEEDS:
        for view, suffix in (("t1", ""), ("flair", "_flair")):
            try:
                codes = S8.load_view(Path(a.exports160k) / f"s{s}_160k.npz", view, a.old_bank, subj, where_old)
            except (ValueError, OSError, KeyError) as e:
                stop(str(e))
            if codes.shape[1] != len(names):
                stop(f"s{s}{suffix}: {codes.shape[1]} boxes, not {len(names)}")
            tag = f"s{s}{suffix}"
            tasks += [(f"{tag}|{c}", "feats", codes[:, b]) for b, c in enumerate(names)]
            sets[tag] = [f"{tag}|{c}" for c in names]
    note(f"{len(tasks)} tasks: boxes (B and X), the whole domain and the codes, T1 and FLAIR")

    report.update(analyse(zb, groups, keys, tasks, sets, a.jobs, note=note, cached_reads=cached_reads, stop=stop))
    report["seconds"] = time.time() - t_start
    if "_S_" in json.dumps(report):
        stop("an ID-like string in the report")
    save()
    note(f"stage {STAGE}: {report['reading']}")


# --- the rules (PC) ---------------------------------------------------------------------------------------------------


def fmt(d, key="gain"):
    return f"{d[key]:+.3f} [{d['interval'][0]:+.3f}, {d['interval'][1]:+.3f}]"


def rules(path, summary=None):
    rep = json.loads(Path(path).read_text())
    if "stopped" in rep:
        text = f"== Stage {STAGE}: stopped: {rep['stopped']}\n"
    else:
        m = rep["margins"]
        lines = [f"== Stage {STAGE}, ADNI: own parts under three definitions (A, N, G) and two reads (U, C); "
                 f"{rep['subjects']} subjects; margins m_ab {m['m_ab']:.3f}, m_c {m['m_c']:.3f}",
                 f"-- G1: B under (A, U) reproduces stage 235 within {rep['g1']['max_diff']:.1e} ({rep['g1']['reads']} "
                 "reads)" + (f"; codes (described) within {rep['codes_check (described)']['max_diff']:.1e}"
                             if "codes_check (described)" in rep else ""),
                 "-- G2: N removes " + "; ".join(f"{g}: {', '.join(v['N_removes'])}" for g, v in rep["g2"].items()),
                 "-- base R2 (mean over columns / weighted by own-part variance):"]
        for d, per in rep["base_r2"].items():
            lines.append(f"   {d}: " + "; ".join(
                f"{g} {v['mean']:.2f}/{v['weighted']:.2f}" + "".join(
                    f", {name} " + "/".join(f"{x:.2f}" for x in v[name].values()) for name in NAMED.get(g, {}))
                for g, v in per.items()))
        cells = rep["cells"]
        lines.append("-- reads (VENT/MTL/DGM) by cell:  " + "  ".join(f"{c:>17s}" for c in cells))
        for s, per in rep["reads"].items():
            lines.append(f"   {s:10s}" + "".join(
                "  " + "/".join(f"{per[c][g]:+.3f}"[:6] for g in READ_GROUPS) for c in cells))
        for src, per in rep["described"].items():
            lines.append(f"-- {src} described comparisons (VENT | MTL | DGM):")
            for k, v in per.items():
                lines.append(f"   {k:22s} " + " | ".join(fmt(v[g]) for g in READ_GROUPS))
        for label, per in rep["earlier_comparisons (described)"].items():
            for g, calls in per.items():
                lines.append(f"-- {label} {g} at {DESCRIBE_MARGIN:.2f}: " + "; ".join(
                    f"{c} {fmt(v)} {v['call']}{'' if v['same_as_AU'] else ' (differs from A U)'}"
                    for c, v in calls.items()))
        for k, v in rep["rules"].items():
            extra = f"; the null's mean X - B is {rep['null_mean_c']:+.3f}" if k.startswith("R241c") else ""
            lines.append(f"rule {k}: {fmt(v)} (read {v['read']:.3f} against {v['against_read']:.3f}; margin "
                         f"{v['margin']:.3f}{extra}) -> {v['verdict']}")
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
    for k in ("old-bank", "new-bank", "work", "parcels", "exports160k", "cached235"):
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

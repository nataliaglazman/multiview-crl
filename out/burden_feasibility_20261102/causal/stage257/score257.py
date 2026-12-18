"""Stage 257 (rules in causal/stage257/NOTES.md, written 17 Dec 22:25 before this code): do the box verdicts that compare
different kinds or widths of features stand with the repaired reader W (core257.py)?

Every feature set is read twice in the same job, on the same people, honest targets and folds: by O, stage 235's corrected
readout with one box per group, and by W, with a box per measure. Each verdict's own rule, margin and words then run on
both. Three parts, one report each:
    codes   V1 to V4 (T1 and aligned FLAIR components, per-box codes, the whole brain beside the box; 1,014 people)
    fine    V5 (the 1 mm-only part beside the 2 mm part, T1 and FLAIR; 1,019 people)
    nets    V6 (stage 252's networks, from the components nets257.py saved; 1,019 people)
Outcome of a verdict: "grid-limited", "stands", "changes clearly" or "changes at the margin" (core257.outcome).
Gates, each stops its part with no reads and no verdict: G1 O gives the published reads within .002 and the published
verdicts in the same words (V4 apart); G2 W held to O's settings equals O within 1e-6 on one box for every feature set; G3
every feature is finite and every block has the rules' width; G4 (nets) the components are stage 252's networks'.
G2 runs before any box is read (amendment A4, 18 Dec), with O's order among settings that score the same. A set past
1e-6 passes G2 when every fold-measure cell past it is a tie up to rounding (amendment A5, 18 Dec; core257.rounding_ties).

The rules are the stages' own code: score235's words, score241.verdict, score247.call, score252.better.

    python score257.py codes OUT.json --bank OLD --new-bank NEW --exports160k DIR --cached235 JSON --cached241 JSON COMMON
    python score257.py fine  OUT.json --bank OLD --bank1 BANK192 --cached247 JSON COMMON
    python score257.py nets  OUT.json --bank OLD --components DIR --cached252 JSON COMMON
        COMMON: --work WORK --parcels PARCELS212.NPZ [--exports156 ... --ae96 ... --ae96-untrained ... --floors ...
                --stage150 ... --manifest ... --anchors ... --freesurfer ...] [--jobs 30] [--subjects-from-bank]
    python score257.py rules OUT.json [OUT.json ...] [--summary TXT]

Everything written to OUT.json is an aggregate over people.
"""

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

import core235 as K
import core254 as C
import core257 as W

STAGE, SEED, RESAMPLES = 257, 257, 1000
GROUPS, RULE_GROUPS = ("VENT", "MTL", "DGM"), ("MTL", "DGM")  # stage 235's order; VENT is described
READERS = ("O", "W")
SEEDS = (42, 1, 2)
SPLITS = ("train", "val", "test")
SET, SAME_BOX = "GEO256", "GEO256_214"
K64, UNITS = 64, 32
READ_TOL, SAME_TOL, BASE_TOL = 0.002, 1e-6, 1e-9
A5 = "ties up to rounding (amendment A5)"
VIEWS = {"T1": "t1", "FLAIR": "flair"}
FINE = {"p2": "2 mm part", "pf": "2 mm and 1 mm-only parts", "p2w": "2 mm part, 128"}
MEASURES = {"VENT": 6, "MTL": 12, "DGM": 8}


# --- one box -------------------------------------------------------------------------------------------------------


def parts_codes(t1, flair, whole, codes):
    """V1 to V4. t1, flair: (training voxels, rows); codes: {set: (n, units)}."""
    import region_adni as R

    return [("T1", R.pcs(*t1), {"T1+whole": whole}, K64), ("FLAIR", R.pcs(*flair), {}, K64)] + \
        [(s, x, {}, UNITS) for s, x in codes.items()]


def parts_fine(view, train, rows):
    """V5 for one scan. train, rows: the box's 1 mm voxels with each 2 mm voxel's eight side by side (stage 247's task)."""
    import region_adni as R
    import score243 as S43
    import score245 as S45
    import score247 as S47

    (tc, tf), (rc, rf) = (S45.split_parts(np.asarray(x, np.float64)) for x in (train, rows))
    tc, tf, rc, rf = (x.astype(np.float32) for x in (tc, tf, rc, rf))
    wide = S43.wide_pcs(tc, rc, S47.WIDE)
    return [(f"{view} p2", wide[:, :K64], {f"{view} pf": R.pcs(tf, rf), f"{view} p2w": wide[:, K64:]}, K64)]


def parts_nets(t1, whole, nets):
    """V6. nets: {set: (n, 64 components, or the averaged channels when fewer)}; their widths are nets257.py's."""
    import region_adni as R

    return [("T1", R.pcs(*t1), {"T1+whole": whole}, K64)] + [(s, x, {}, w) for s, (x, w) in nets.items()]


PARTS = {"codes": parts_codes, "fine": parts_fine, "nets": parts_nets}


def read_box(box, kind, payload, lay, gate=False):
    """Every feature set of one box under both readers: {set: {"O": (predictions, inner scores), "W": ..., "settings":
    picks[fold][column]}}, predictions in standardized-target units. A set with two blocks: O reads them side by side as
    one matrix, W as two weighted blocks. `gate`: no reads, only how far W held to O's settings is from O, per set (G2)."""
    centres = [h.mean(0) for h in lay.honest]
    centred = [h - c for h, c in zip(lay.honest, centres)]
    mu, sd = lay.u.mean(0), lay.u.std(0)

    def back(pred):
        p = pred.copy()
        for (_, te), c in zip(lay.splits, centres):
            p[te] += c
        return (p - mu) / np.where(sd > 0, sd, 1.0)

    out = {"box": box, "reads": {}, "same": {}, "ties": {}}
    for name, first, seconds, width in PARTS[kind](*payload):
        blocks = {name: (first, width), **{s: (x, K64) for s, x in seconds.items()}}
        for s, (x, w) in blocks.items():
            if not np.isfinite(x).all():
                return {"box": box, "bad": f"{s} is not finite"}
            if x.shape[1] != w:
                return {"box": box, "bad": f"{s} has a block {x.shape[1]} wide, not {w}"}
        new = None if gate else W.read(first, seconds, centred, lay.splits)
        for s in (None, *seconds):
            x = first if s is None else np.hstack([first, seconds[s]])
            o = K.corrected_reads(x, lay.honest, lay.u, lay.splits)
            if gate:
                held = W.held_to_old(x, centred, lay.splits)
                d = np.abs(back(held["pred"]) - o[0])
                out["same"][s or name] = float(d.max())
                if d.max() > SAME_TOL:  # amendment A5: are the cells past it ties up to rounding?
                    cells = [(f, c) for f, (_, te) in enumerate(lay.splits) for c in range(d.shape[1])
                             if d[te, c].max() > SAME_TOL]
                    o_raw = K.reads_folds(x, centred, lay.splits)[0]
                    ties = W.rounding_ties(x, centred, lay.splits, o_raw, held, cells, np.where(sd > 0, sd, 1.0))
                    for t in ties:
                        t["difference"] = float(d[lay.splits[t["fold"]][1], t["column"]].max())
                    out["ties"][s or name] = ties
            else:
                out["reads"][s or name] = {"O": o, "W": (back(new[s]["pred"]), new[s]["inner"]), "settings": new[s]["picks"]}
    return out


# --- a feature set's read -------------------------------------------------------------------------------------------


def measure_names(groups):
    import region_adni as R

    keys = [f"asym:{w[0]}/{w[1]}" if k == "asym" else f"lobe:{w}" if k == "lobe" else w
            for items in R.GROUPS.values() for k, w in items]
    return [keys[j] for g in GROUPS for j in groups[g]]


class Family:
    """One feature set over its boxes: O picks a box per group (core235.chosen), W one per measure (core254.chosen), both
    on training folds."""

    def __init__(self, members, lay):
        self.names = list(members)
        n, m = lay.u.shape
        self.pred, self.boxes = {"O": np.zeros((n, m))}, {"O": [[None] * m for _ in lay.splits]}
        preds, inners = ({c: members[c]["O"][i] for c in self.names} for i in (0, 1))
        for g in GROUPS:
            p, picks = K.chosen(self.names, preds, inners, lay.splits, lay.ms[g], lay.hw[g])
            self.pred["O"][:, lay.ms[g]] = p[:, lay.ms[g]]
            for row, c in zip(self.boxes["O"], picks):
                for j in lay.ms[g]:
                    row[j] = c
        p, picks = C.chosen([members[c]["W"][0] for c in self.names], [members[c]["W"][1] for c in self.names], lay.splits)
        self.pred["W"], self.boxes["W"] = p, [[self.names[b] for b in row] for row in picks]
        self.settings = [[members[c]["settings"][f][j] for j, c in enumerate(row)] for f, row in enumerate(self.boxes["W"])]
        self.each = {r: 1 - ((lay.tu - self.pred[r]) ** 2).mean(0) / lay.tu.var(0) for r in READERS}

    def read(self, lay, r, g):
        return C.group_read(lay.tu, self.pred[r], lay.ms[g], lay.wu[g])

    def report(self, lay, names):
        s = {g: [row[j] for row in self.settings for j in lay.ms[g]] for g in GROUPS}
        return {
            "reads": {r: {g: self.read(lay, r, g) for g in GROUPS} for r in READERS},
            "at the grid's end": {g: W.at_grid_end(self.settings, self.each["W"], lay.ms[g]) for g in GROUPS},
            "measures": {k: [float(self.each[r][j]) for r in READERS] for j, k in enumerate(names)},
            "boxes": {r: {g: dict(Counter(row[j] for row in self.boxes[r] for j in lay.ms[g]).most_common()) for g in GROUPS}
                      for r in READERS},
            "settings": {g: {"gammas": {str(v): float(np.mean([x[1] == v for x in s[g]])) for v in W.GAMMAS},
                             "alphas": {str(v): float(np.mean([x[2] == v for x in s[g]])) for v in W.ALPHAS},
                             "own scale kept": float(np.mean([x[0] == "kept" for x in s[g]])),
                             "mean weight of the second block": float(np.mean([x[3][2] for x in s[g]]))} for g in GROUPS}}


# --- the verdicts ----------------------------------------------------------------------------------------------------


def as_old(c, reader):
    return {"gain": c[reader][0], "interval": list(c[reader][1:])}


def row(words, published, clear, ends, comps, **more):
    """One verdict's line in the report. words: {reader: the rule's words}."""
    out = W.outcome(published, words["W"], clear, ends)
    return {"published": published, **words, "outcome": out, "at the grid's end": ends, "comparisons": comps, **more}


def by_seeds(comps, words, published, ends):
    """V1 and V2: the call that two of three seeds share. Clear: in two of three seeds the shift is clear of zero in the
    verdict's direction."""
    import score235 as S35

    calls = {r: {s: W.call(*c[r], S35.MARGIN) for s, c in comps.items()} for r in READERS}
    said = {r: S35.seeds_verdict(calls[r], words) for r in READERS}
    rank = {r: W.RANK.get(S35.seeds_verdict(calls[r], {}), 0) for r in READERS}
    up, down = (sum(test(c["shift"]) for c in comps.values()) >= 2 for test in (lambda x: x[1] > 0, lambda x: x[2] < 0))
    way = rank["W"] - rank["O"]
    return row(said, published, up if way > 0 else down if way < 0 else up or down, ends, comps, calls=calls)


def t1_over_flair(c, published, ends):
    import score235 as S35

    m = W.moved(c, S35.MARGIN)
    return row({r: S35.WORDS["R227b"][m[r]] for r in READERS}, published, m["clear"], ends, {"T1 - FLAIR": c})


def whole_brain(c, published, ends):
    import score241 as S41

    said = {r: S41.verdict("R241c", as_old(c, r), S41.M_C, None)[1] for r in READERS}
    rank = {"closed": 0, "unresolved": 1, "the whole brain still adds": 2}
    way = rank[said["W"]] - rank[published]
    clear = c["shift"][1] > 0 if way > 0 else c["shift"][2] < 0
    return row(said, published, clear, ends, {"box and whole brain - box": c})


def both_needed(now, published, moves):
    """Whether a change in a rule that needs two gains is clear: a pass gained needs every comparison that flipped up to
    be clear; a pass lost, any that flipped down."""
    flips = [m for m in moves if m["flips"]]
    up, down = ([m["clear"] for m in flips if W.RANK[m["W"]] > W.RANK[m["O"]]],
                [m["clear"] for m in flips if W.RANK[m["W"]] < W.RANK[m["O"]]])
    return (bool(up) and all(up)) if now > published else any(down)


def fine_detail(vs_2mm, vs_width, published, ends):
    import score247 as S47

    said = {r: S47.call(as_old(vs_2mm, r), as_old(vs_width, r)) for r in READERS}
    rank = {"less": -1, "no different": 0, "adds": 1}
    moves = [W.moved(c, S47.MARGIN) for c in (vs_2mm, vs_width)]
    clear = both_needed(rank[said["W"]], rank[published], moves)
    return row(said, published, clear, ends, {"together - 2 mm part": vs_2mm, "together - width control": vs_width})


def network(bar, twin, published, ends):
    """V6 for one network and group, and the rules' middle line."""
    import score252 as S52

    ok = {r: S52.better({"bar": as_old(bar, r), "twin": as_old(twin, r)}) for r in READERS}
    said = {r: "better" if ok[r] else "not better" for r in READERS}
    clear = both_needed(ok["W"], published == "better", [W.moved(c, S52.MARGIN) for c in (bar, twin)])
    ahead = min(bar["W"][1], twin["W"][1]) > 0
    return row(said, published, clear, ends, {"network - T1 components": bar, "network - random twin": twin},
               reading="passes" if ok["W"] else "ahead by less than the margin" if ahead else "not ahead")


# --- the job ---------------------------------------------------------------------------------------------------------


class Job:
    """One part's report, its stops and the people it reads."""

    def __init__(self, out, part, a):
        self.out, self.a, self.t0 = out, a, time.time()
        self.report = {"stage": STAGE, "part": part, "seed": SEED, "reader W": {
            "gammas": list(W.GAMMAS), "alphas": list(W.ALPHAS), "scalings": list(W.SCALINGS),
            "weights of the second block": [w[2] for w in W.WEIGHTS]}}

    def save(self):
        self.report["seconds"] = round(time.time() - self.t0)
        text = json.dumps(self.report, indent=1)
        if "_S_" in text:
            self.report = {"stage": STAGE, "stopped": "an ID-like string in the report"}
            Path(self.out).write_text(json.dumps(self.report) + "\n")
            raise SystemExit(f"stage {STAGE} stops: an ID-like string in the report")
        Path(self.out).write_text(text + "\n")

    def stop(self, reason):
        for k in ("sets", "comparisons", "verdicts"):
            self.report.pop(k, None)  # a failed gate leaves no reads
        self.report["stopped"] = reason
        self.save()
        raise SystemExit(f"stage {STAGE} stops: {reason}")

    def note(self, text):
        print(f"{text} ({time.time() - self.t0:.0f} s)", flush=True)

    def cached(self, k):
        rep = json.loads(Path(getattr(self.a, f"cached{k}")).read_text())
        if "stopped" in rep:
            self.stop(f"stage {k}'s score.json is a stopped report")
        return rep

    def people(self):
        """Stage 156's subjects in its order, its table and the measure groups."""
        import region_adni as R
        import score179 as S

        z, _, _, _ = R.load_work(Path(self.a.work))
        groups = R.column_groups()
        if self.a.subjects_from_bank:  # the PC stand-in test only
            subjects, z_re = np.array(list(R.bank_index(self.a.bank))), z
        else:
            subjects, z_re, _ = S.subjects_156(self.a)
        if len(subjects) != len(z) or not np.allclose(z_re, z, atol=1e-9):
            self.stop(f"G1: stage 156's subjects could not be rebuilt ({len(subjects)} against {len(z)} rows)")
        if {g: len(groups[g]) for g in GROUPS} != MEASURES:
            self.stop(f"the groups have {[len(groups[g]) for g in GROUPS]} measures")
        self.names = measure_names(groups)
        return subjects, z, groups

    def layout(self, z, groups):
        """Stage 235's corrected targets for these rows: own parts from bases fitted in the readout's own folds."""
        import score235 as S35

        splits, u = K.outer_splits(len(z)), np.zeros(z.shape)
        for g in GROUPS:
            others = [j for j in range(z.shape[1]) if j not in groups[g]]
            u[:, groups[g]] = K.base_oof(z[:, others], z[:, groups[g]], splits)
        self.lay = S35.Layout(z, u, groups, splits, honest_u=u)
        self.report["subjects"] = int(len(z))
        self.note(f"{len(z)} people; own parts and honest training targets built")

    def boxes(self):
        import score212 as SC2

        p = np.load(self.a.parcels)
        labels, domain = p[SET], p["domain"].astype(bool)
        named = SC2.parcel_names(SET, labels)
        self.same = SAME_BOX if SAME_BOX in named else list(named)[0]
        if self.same != SAME_BOX and not self.a.subjects_from_bank:
            self.stop(f"no box {SAME_BOX}")
        return labels, domain, named

    def gate(self, kind, tasks):
        """G2, and G3 for its box, before any box is read (amendment A4). A set past SAME_TOL passes when every cell past
        it is a tie up to rounding (amendment A5); those cells are listed. tasks(only) gives that one box's payload."""
        ((box, payload),) = tasks(self.same)
        r = read_box(box, kind, payload, self.lay, gate=True)
        if "bad" in r:
            self.stop(f"G3: {box}: {r['bad']} (G2's box)")
        same, ties = r["same"], r["ties"]
        g2 = self.report.setdefault("g2", {"box": self.same, "sets": 0, "max_diff": 0.0})
        g2["sets"] += len(same)
        g2["max_diff"] = max(g2["max_diff"], *same.values())
        for s, cells in ties.items():
            g2.setdefault(A5, {})[s] = [{"measure": self.names[t["column"]], **t} for t in cells]
        loose = {s: x for s, x in same.items()
                 if x > SAME_TOL and not (ties.get(s) and all(t["tie up to rounding"] for t in ties[s]))}
        if loose:
            s = max(loose, key=loose.get)
            self.stop(f"G2: W held to O's settings is not O ({s}: {loose[s]:.1e}; not a tie up to rounding)")
        self.gated = getattr(self, "gated", set()) | set(same)
        self.save()
        n = sum(len(c) for c in ties.values())
        self.note(f"G2 on {box}, before any read: W held to O's settings equals O within {max(same.values()):.1e} "
                  f"({len(same)} feature sets)" + (f"; {n} cells past {SAME_TOL:g} are {A5}" if n else ""))

    def read(self, kind, tasks):
        """{set: {box: its reads}}; stops at G3, or when a set did not pass G2 first. tasks() gives (box, payload) for
        every box, in order."""
        from joblib import Parallel, delayed

        got = Parallel(n_jobs=self.a.jobs, backend="loky", max_nbytes=None)(
            delayed(read_box)(box, kind, payload, self.lay) for box, payload in tasks())
        bad = [f"{r['box']}: {r['bad']}" for r in got if "bad" in r]
        if bad:
            self.stop(f"G3: {bad[0]} ({len(bad)} boxes)")
        loose = set(got[0]["reads"]) - getattr(self, "gated", set())
        if loose:
            self.stop(f"G2 has not run for {sorted(loose)[0]} ({len(loose)} sets)")
        self.save()
        self.note(f"{len(got)} boxes read, {len(got[0]['reads'])} feature sets each")
        return {s: {r["box"]: r["reads"][s] for r in got} for s in got[0]["reads"]}

    def families(self, sets):
        self.fam = {s: Family(members, self.lay) for s, members in sets.items()}

    def g1(self, published):
        """O's reads against the published ones: {set: {group: read}}."""
        checks = [(f"{s} {g}", self.fam[s].read(self.lay, "O", g), then[g]) for s, then in published.items() for g in GROUPS]
        worst = max(checks, key=lambda c: abs(c[1] - c[2]))
        self.report["g1"] = {"reads": len(checks), "max_diff": abs(worst[1] - worst[2]), "worst": worst[0]}
        if not abs(worst[1] - worst[2]) <= READ_TOL:
            self.stop(f"G1: O does not reproduce the published reads ({worst[0]}: {worst[1]:.4f} against {worst[2]:.4f})")
        self.note(f"G1: O reproduces {len(checks)} published reads within {abs(worst[1] - worst[2]):.1e}")

    def compare(self, pairs):
        """{"x - y": {group: core257.gains}}, kept in the report."""
        lay, out = self.lay, {}
        for x, y in pairs:
            w, o = ((self.fam[x].pred[r], self.fam[y].pred[r]) for r in ("W", "O"))
            out[f"{x} - {y}"] = {g: W.gains(lay.tu, w, o, lay.ms[g], lay.wu[g], SEED, RESAMPLES) for g in GROUPS}
        return out

    def ends(self, g, *sets):
        return {s: W.at_grid_end(self.fam[s].settings, self.fam[s].each["W"], self.lay.ms[g]) for s in sets}

    def finish(self, comparisons, verdicts, free=()):
        """G1's second half (O's words are the published ones, but for the `free` verdicts), then the report."""
        wrong = [f"{k}: {v['O']} against {v['published']}" for k, v in verdicts.items()
                 if v["O"] != v["published"] and not k.startswith(tuple(free) or "-")]
        if wrong:
            self.stop(f"G1: O does not give the published verdict ({wrong[0]})")
        self.report["sets"] = {s: f.report(self.lay, self.names) for s, f in self.fam.items()}
        self.report["comparisons"], self.report["verdicts"] = comparisons, verdicts
        self.save()
        self.note("; ".join(f"{k}: {v['outcome']}" for k, v in verdicts.items()))


def codes(out, a):
    """V1 to V4."""
    import region_adni as R
    import score218 as S8
    import score223 as SC3
    import score235 as S35
    import score234 as S4

    job = Job(out, "codes", a)
    c235, c241 = job.cached(235), job.cached(241)
    try:
        reads = {s: c235["reads"]["corrected"]["pass_b"][s] for s in
                 ["T1", "FLAIR"] + [f"s{s}{x}" for s in SEEDS for x in ("", "_flair")]}
        words = {f"{v} {g}": c235["verdicts"]["corrected"][f"{r} {g}"]["verdict"]
                 for v, r in (("V1", "D218"), ("V2", "R227c"), ("V3", "R227b")) for g in RULE_GROUPS}
        words.update({f"V4 {g}": c241["rules"][f"R241c {g}"]["verdict"] for g in RULE_GROUPS})
        n_then = c235["subjects"]["pass_b"]
    except KeyError as e:
        job.stop(f"a cached report lacks its reads or verdicts ({e})")

    old, new = ({sp: np.load(Path(b) / f"{sp}_ids.npy", allow_pickle=True).astype(str) for sp in SPLITS}
                for b in (a.bank, a.new_bank))
    dropped = set(np.concatenate(list(old.values()))) - set(np.concatenate(list(new.values())))
    for sp in SPLITS:
        if list(new[sp]) != [s for s in old[sp] if s not in dropped]:
            job.stop(f"the new bank's {sp} ids are not the old bank's minus the dropped, in order")
    subjects, z, groups = job.people()
    keep = np.array([s not in dropped for s in subjects])
    subj = subjects[keep]
    if len(subj) != n_then:
        job.stop(f"{len(subj)} matched people, stage 235 read {n_then}")
    job.layout(z[keep], groups)

    labels, domain, named = job.boxes()
    flat, where = labels[domain], R.bank_index(a.new_bank)
    train, rows = {}, {}
    for view, key in VIEWS.items():
        dom = SC3.masked_voxels(a.new_bank, domain, key)
        train[view], rows[view] = dom["train"], np.stack([dom[where[s][0]][where[s][1]] for s in subj])
        del dom
    whole = S4.pcs(train["T1"], rows["T1"], K64)
    code = {}
    for s in SEEDS:
        for key, tail in (("t1", ""), ("flair", "_flair")):
            try:
                x = S8.load_view(Path(a.exports160k) / f"s{s}_160k.npz", key, a.bank, subj, R.bank_index(a.bank))
            except (ValueError, OSError, KeyError) as e:
                job.stop(f"G3: {e}")
            if x.shape[1] != len(named):
                job.stop(f"G3: s{s}{tail} has {x.shape[1]} boxes, not {len(named)}")
            code[f"s{s}{tail}"] = x
    job.note("voxels, the whole brain's components and the codes are in memory")

    def tasks(only=None):
        for i, (c, v) in enumerate(named.items()):
            if only in (None, c):
                at = np.flatnonzero(flat == v)
                yield c, ((train["T1"][:, at], rows["T1"][:, at]), (train["FLAIR"][:, at], rows["FLAIR"][:, at]), whole,
                          {s: x[:, i] for s, x in code.items()})

    job.gate("codes", tasks)
    job.families(job.read("codes", tasks))
    job.g1(reads)
    comp = job.compare([(f"s{s}", y) for y in ("T1", "FLAIR") for s in SEEDS] + [("T1", "FLAIR"), ("T1+whole", "T1")]
                       + [(f"s{s}_flair", "FLAIR") for s in SEEDS])
    v = {}
    for g in RULE_GROUPS:
        names = [f"s{s}" for s in SEEDS]
        v[f"V1 {g}"] = by_seeds({s: comp[f"{s} - T1"][g] for s in names}, S35.CODE_WORDS, words[f"V1 {g}"],
                                job.ends(g, *names, "T1"))
        v[f"V2 {g}"] = by_seeds({s: comp[f"{s} - FLAIR"][g] for s in names}, {}, words[f"V2 {g}"],
                                job.ends(g, *names, "FLAIR"))
        v[f"V3 {g}"] = t1_over_flair(comp["T1 - FLAIR"][g], words[f"V3 {g}"], job.ends(g, "T1", "FLAIR"))
        v[f"V4 {g}"] = whole_brain(comp["T1+whole - T1"][g], words[f"V4 {g}"], job.ends(g, "T1", "T1+whole"))
    job.finish(comp, dict(sorted(v.items())), free=("V4",))


def fine(out, a):
    """V5."""
    import region_adni as R
    import score190 as S90
    import score223 as SC3
    import score243 as S43
    import score245 as S45

    job = Job(out, "fine", a)
    c247 = job.cached(247)
    try:
        reads = {f"{view} {s}": c247["reads"]["corrected"][view][s] for view in VIEWS for s in FINE}
        words = {f"V5 {view} {g}": c247["calls"][view][g] for view in VIEWS for g in RULE_GROUPS}
        n_then, offsets_then = c247["subjects"], c247["offsets"]
    except KeyError as e:
        job.stop(f"stage 247's report lacks its reads or calls ({e})")
    if not S90.same_subjects(a.bank1, a.bank):
        job.stop("G1: the 1 mm and 2 mm banks do not hold the same subjects in the same order")
    offsets = S90.grid_offsets(a.bank1, a.bank)
    if list(offsets) != offsets_then:
        job.stop(f"G1: the banks' offsets {list(offsets)} are not stage 247's {offsets_then}")
    subjects, z, groups = job.people()
    if len(subjects) != n_then:
        job.stop(f"{len(subjects)} people, stage 247 read {n_then}")
    job.layout(z, groups)
    labels, domain, named = job.boxes()
    try:
        domain1, cell1, flat1, _, _ = S45.cells(domain, labels, offsets)
    except ValueError as e:
        job.stop(f"G3: {e}")
    picks = S43.subject_rows(R.bank_index(a.bank), subjects)
    sets = {}
    for gate in (True, False):  # G2 for both scans before either is read
        for view, key in VIEWS.items():
            dom = SC3.masked_voxels(a.bank1, domain1, key)

            def tasks(only=None):
                for c, v in named.items():
                    if only in (None, c):
                        at = S45.by_cell(np.flatnonzero(flat1 == v), cell1)
                        yield c, (view, dom["train"][:, at], S43.box_rows(dom, picks, len(subjects), at))

            if gate:
                job.gate("fine", tasks)
            else:
                sets.update(job.read("fine", tasks))
            del dom
    job.families(sets)
    job.g1(reads)
    comp = job.compare([(f"{view} pf", f"{view} {s}") for view in VIEWS for s in ("p2", "p2w")]
                       + [(f"{view} p2w", f"{view} p2") for view in VIEWS])
    job.finish(comp, {f"V5 {view} {g}": fine_detail(comp[f"{view} pf - {view} p2"][g], comp[f"{view} pf - {view} p2w"][g],
                                                    words[f"V5 {view} {g}"],
                                                    job.ends(g, *(f"{view} {s}" for s in FINE)))
                      for view in VIEWS for g in RULE_GROUPS})


def ids_digest(bank):
    """A bank's subjects in order, as one number: proves that two jobs read the same rows without naming anyone."""
    h = hashlib.sha256()
    for sp in SPLITS:
        h.update((sp + "\n" + "\n".join(np.load(Path(bank) / f"{sp}_ids.npy", allow_pickle=True).astype(str))).encode())
    return h.hexdigest()


def nets(out, a):
    """V6."""
    import region_adni as R
    import score223 as SC3
    import score234 as S4
    import score252 as S52

    job = Job(out, "nets", a)
    c252 = job.cached(252)
    try:
        reads = c252["reads"]
        won = S52.verdict(c252["comparisons"])
        n_then = c252["subjects"]
    except KeyError as e:
        job.stop(f"stage 252's report lacks its reads ({e})")
    meta = json.loads((Path(a.components) / "components257.json").read_text())
    if "stopped" in meta or not meta.get("done"):
        job.stop("G4: the network job stopped or did not finish")
    labels, domain, named = job.boxes()
    if meta["ids_sha256"] != ids_digest(a.bank) or meta["boxes"] != list(named):
        job.stop("G4: the components are for other people or other boxes")
    subjects, z, groups = job.people()
    if len(subjects) != n_then:
        job.stop(f"{len(subjects)} people, stage 252 read {n_then}")
    where, start, k = R.bank_index(a.bank), {}, 0
    for sp in SPLITS:
        start[sp], k = k, k + meta["split_sizes"][sp]
    at = np.array([start[where[s][0]] + where[s][1] for s in subjects])
    levels, held = {}, {}
    for name, x in meta["files"].items():  # name: "mae 4mm" or "mae 4mm averaged"
        path = Path(a.components) / x["file"]
        if sha256(path) != x["sha256"]:
            job.stop(f"G4: {x['file']} is not the file the network job wrote")
        held[name] = np.load(path)[:, at].astype(np.float64)
        net, _, tail = name.partition(" ")
        levels.setdefault(net + (f" {S52.AVERAGED}" if tail.endswith(S52.AVERAGED) else ""), []).append(name)
    if {n for n in levels if " " not in n} != set(S52.ORDER):
        job.stop(f"G4: the components are for {sorted(levels)}")
    job.report["g4"] = {"networks": meta["networks"], "files": len(held)}
    job.layout(z, groups)
    dom, flat = SC3.masked_voxels(a.bank, domain, "t1"), labels[domain]
    train, rows = dom["train"], np.concatenate([dom[sp] for sp in SPLITS])[at]
    del dom
    whole = S4.pcs(train, rows, K64)
    job.note(f"G4: {len(held)} component files of stage 252's networks; voxels in memory")

    def tasks(only=None):
        for i, (c, v) in enumerate(named.items()):
            if only in (None, c):
                vox = np.flatnonzero(flat == v)
                yield c, ((train[:, vox], rows[:, vox]), whole,
                          {s: (x[i], meta["files"][s]["width"]) for s, x in held.items()})

    job.gate("nets", tasks)
    sets = job.read("nets", tasks)
    for net, names in levels.items():  # a network's family: every level and box, chosen together as in stage 252
        sets[net] = {f"{s.removeprefix(net.split()[0]).strip()}|{c}": x for s in names for c, x in sets[s].items()}
    job.families(sets)
    job.g1({s: reads[s] for s in ("T1", *S52.ORDER)})
    off = [abs(job.fam[s].read(job.lay, "O", g) - reads[s][g]) for s in sets if s in reads for g in GROUPS]
    job.report["g1"]["every read, levels and averages too (described)"] = {"reads": len(off), "max_diff": max(off)}
    pairs = [(net, y) for net, twin in S52.TWIN.items() for y in ("T1", twin, "T1+whole")]
    tail = f" {S52.AVERAGED}"
    pairs += [(net + tail, y) for net, twin in S52.TWIN.items() for y in ("T1", twin + tail, "T1+whole")]
    comp = job.compare(pairs + [("T1+whole", "T1")])
    job.finish(comp, {f"V6 {net} {g}": network(comp[f"{net} - T1"][g], comp[f"{net} - {twin}"][g],
                                               "better" if g in won.get(net, []) else "not better",
                                               job.ends(g, net, "T1", twin))
                      for net, twin in S52.TWIN.items() for g in RULE_GROUPS})


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


# --- the rules -------------------------------------------------------------------------------------------------------


def fmt(d):
    return f"{d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]"


def rules(paths, summary=None):
    lines, counts = [], Counter()
    for path in paths:
        rep = json.loads(Path(path).read_text())
        if "stopped" in rep:
            lines.append(f"== Stage {STAGE}, {rep.get('part', '?')}: stopped: {rep['stopped']}")
            continue
        ties = sum(len(c) for c in rep["g2"].get(A5, {}).values())
        lines.append(f"== Stage {STAGE}, {rep['part']}: {rep['subjects']} people; G1 {rep['g1']['reads']} published reads "
                     f"within {rep['g1']['max_diff']:.1e} and the published verdicts; G2 {rep['g2']['max_diff']:.1e} "
                     f"({rep['g2']['sets']} sets" + (f"; {ties} cells past {SAME_TOL:g} are {A5}" if ties else "")
                     + "); G3 passed" + ("; G4 passed" if "g4" in rep else ""))
        lines.append(f"-- reads under the old reader -> the new one, {'/'.join(GROUPS)} (share of fits at the grid's end)")
        for s, x in rep["sets"].items():
            lines.append(f"   {s:24s} " + ", ".join(
                f"{x['reads']['O'][g]:.3f} -> {x['reads']['W'][g]:.3f} ("
                + ("not judged" if x["at the grid's end"][g] is None else format(x["at the grid's end"][g], ".2f"))
                + ")" for g in GROUPS))
        lines.append("-- comparisons: gain under W; under O; the shift")
        for k, per in rep["comparisons"].items():
            lines += [f"   {k} {g}: {fmt(c['W'])}; {fmt(c['O'])}; {fmt(c['shift'])}" for g, c in per.items()]
        for k, v in rep["verdicts"].items():
            counts[v["outcome"]] += 1
            lines.append(f"rule {k}: {v['outcome'].upper()}: published \"{v['published']}\", W \"{v['W']}\""
                         + (f" ({v['reading']})" if "reading" in v else "")
                         + "; W's gains " + ", ".join(f"{n} {fmt(c['W'])}" for n, c in v["comparisons"].items()))
    lines.append(f"READING: {sum(counts.values())} verdicts: " + ", ".join(f"{n} {k}" for k, n in counts.most_common()))
    text = "\n".join(lines) + "\n"
    if summary:
        Path(summary).write_text(text)
    print(text, end="")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rules")
    r.add_argument("paths", nargs="+")
    r.add_argument("--summary")
    for cmd, own in (("codes", ("new-bank", "exports160k", "cached235", "cached241")), ("fine", ("bank1", "cached247")),
                     ("nets", ("components", "cached252"))):
        s = sub.add_parser(cmd)
        s.add_argument("out")
        for opt in ("bank", "work", "parcels", *own):
            s.add_argument(f"--{opt}", required=True)
        for opt in ("exports156", "ae96", "ae96-untrained", "floors", "stage150", "manifest", "anchors", "freesurfer"):
            s.add_argument(f"--{opt}")
        s.add_argument("--jobs", type=int, default=30)
        s.add_argument("--subjects-from-bank", action="store_true")
    a = p.parse_args(argv)
    if a.cmd == "rules":
        return rules(a.paths, a.summary)
    {"codes": codes, "fine": fine, "nets": nets}[a.cmd](a.out, a)


if __name__ == "__main__":
    main()

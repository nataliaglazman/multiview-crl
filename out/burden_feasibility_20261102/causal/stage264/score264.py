"""Stage 264 (rules in causal/stage264/NOTES.md, written 18 Dec 13:34 before this code): do stage 221's box codes agree
across seeds more than the same networks did before training?

Two kinds of code, seeds 42, 1 and 2, each a T1-side and a FLAIR-side code of 32 units per box (stage 212's 256 GEO256
boxes):
    trained  stage 218's 160,000-step exports (adni/stage218/exports/s{seed}_160k.npz): stage 221's codes
    twin     the same networks before any training step (stage 213's adni/stage213/exports/s{seed}_untrained.npz)
Shared part of one code in one box: stage 221's (adni_width.unseen_variates, the call stage 221's box_width makes, without
the charts): the kept directions' T1-side values in CCA order, for every person.
Seed agreement A(kind, seed s, box): the R2 on the read people (around their mean, averaged over the target's directions)
of seed s's shared part, predicted by reader W (core257.read) from each other seed's of the same kind, averaged over the
two other seeds.
    matched  the target cut to its first k directions, k = the fewest kept among the box's six codes, predicted from
             the other seed's whole shared part (the rule; amendment A2)
    whole    the target's whole shared part (the figure's measure; described)
Rule R264: d(s) = the median over boxes of A(trained, s) - A(twin, s), matched, read with W; its interval from 1,000
resamples of the read people (seed 264), the same resamples for both kinds.
Gates: G1 the inputs; G2 every unit varies on the training people; G5 each twin differs from its trained code (these three
before any CCA); G3 the trained shared parts rebuild stage 221's counts and first-direction correlations (before any
read); G4 stage 221's reader on them gives stage 221's seed agreement in the boxes no seed charted. A failed gate stops
the job, and its report keeps no reads.

    python score264.py run OUT.json --bank BANK --trained DIR --twins DIR --stage221 SCORE221.json [--jobs 16]
                                    [--stand-in]
    python score264.py rules OUT.json [--summary TXT]

--stand-in (the PC test only): checksums, split sizes and the 256 boxes are not required. Everything written to OUT.json
is an aggregate over people; the codes and the shared parts stay in memory.
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

import core257 as W257

STAGE, BOXES, UNITS = 264, 256, 32
SEEDS = (42, 1, 2)
KINDS = ("trained", "twin")
READS = ("matched", "whole")
SPLITS = ("train", "val", "test")
SEED, RESAMPLES = 264, 1000
MARGIN, WIDE = 0.05, 0.10  # the rule's margin; a seed neither more nor less, its interval wider than WIDE: unresolved
LEFT_OUT = 64  # more boxes left out than this and the verdict names the boxes it stands on
FIRST_TOL, TIE_TOL, AGREE_TOL = 5e-4, 5e-4, 2e-3  # G3 (first direction; near ties of a count) and G4
MIN_G4 = 0.5  # G4 must check at least half of the boxes
CONSTANT = 1e-12  # G2: a unit whose SD on the training people is at most this is constant
EXPECT_SIZES = (1121, 275, 156)
FILES = {"trained": "s{}_160k.npz", "twin": "s{}_untrained.npz"}
EXPECT_SHA = {  # sha256 on the cluster, 18 Dec: the trained files stages 221, 257 and 261 read; stage 213's twins
    "s42_160k.npz": "abfed378303b74577e3548c3d5bea11e500b265057781d3abd88ff9eb4e1ad08",
    "s1_160k.npz": "ceaa250c17331f17f21e39d9bb1a7434eb92812ff343d1af12d22916c18265f5",
    "s2_160k.npz": "6d1315225163b00b33311a7595a3b20ec409ef22d5e9c5fb4a52da6cc8d63c24",
    "s42_untrained.npz": "d2e31e63f5e674a480615dffeed6fa95a5091ecf85746a27b8d0b835817239b6",
    "s1_untrained.npz": "fa8e159af60edcd0b3e7a5ac0b891519c2e748216af28f3f024611f9eb324f24",
    "s2_untrained.npz": "1729a9da3a6094206fb4e7ac2e69589b8dcc3ee78bef3b346211d3b836455441",
    "score221.json": "4c690819ee144eb2ec851d479a9446a38ebe08538373a041cf7925d5cf1d9561",
}


READER_SHA = "f574b3d245776c4fc9b2ebdd5fe32f2cae29581736a3200c2990d6df11f64187"  # core257.read's source and W's settings


def reader_digest():
    """sha256 of core257.read's source and W's settings: what this stage uses of core257 (the PC's 12:32 copy and the
    cluster's 07:14 copy differ only in held_to_old, stage 257's own gate fix)."""
    import inspect

    text = inspect.getsource(W257.read) + repr((W257.GAMMAS, W257.ALPHAS, W257.SCALINGS, W257.WEIGHTS, W257.SEEN,
                                                W257.GRID_END, W257.MIN_FITS))
    return hashlib.sha256(text.encode()).hexdigest()


# --- measures --------------------------------------------------------------------------------------------------------


def counts_matrix(n, resamples=RESAMPLES, seed=SEED):
    """Row 0: every read person once (the point). Rows 1..: resamples of the read people with replacement, as counts."""
    rng = np.random.default_rng(seed)
    return np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1.0 / n), size=resamples)]).astype(np.float64)


def unit_mean(y, yhat, counts):
    """R2 per column around each resample's own mean, averaged over the columns: one value per row of counts."""
    sse = counts @ ((y - yhat) ** 2)
    s1, s2 = counts @ y, counts @ (y * y)
    sst = s2 - s1 ** 2 / counts.sum(1, keepdims=True)
    return (1 - sse / sst).mean(1)


def column_r2(y, yhat):
    return 1 - ((y - yhat) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)


def interval(values):
    """(point, low, high): values[0] is the point, values[1:] the resamples."""
    lo, hi = np.percentile(values[1:], [2.5, 97.5])
    return float(values[0]), float(lo), float(hi)


def shared_part(t1, fl, tr, te):
    """Stage 221's shared part of one code in one box: box_width's own call (set_held, then unseen_variates with a fresh
    default_rng(0)), without the charts. t1, fl: (n, 32), every person, the rows tr (training) first. Returns (the kept
    directions' T1-side values for every person (n, kept), {kept, every direction's held-out cross-scan correlation and
    its shuffled-pairing 95th percentile})."""
    import adni_width as W

    W.set_held(len(tr))
    u_train, u_test, _, _, info = W.unseen_variates(np.stack([t1[tr], fl[tr]]), np.stack([t1[te], fl[te]]),
                                                    np.random.default_rng(0))
    block = np.concatenate([u_train[0], u_test[0]]).astype(np.float64)
    return block, {"kept": int(info["kept"]), "agreement": [float(x) for x in info["unseen_agreement"]],
                   "null95": [float(x) for x in info["unseen_null95"]]}


def w_predict(source, targets, tr, te):
    """Reader W (core257.read, the block alone), fitted on rows tr: (predictions of rows te in the targets' units, W's
    picks per target column, each (scaling, gamma, alpha, weights))."""
    mu = targets[tr].mean(0)
    r = W257.read(source, {}, [targets[tr] - mu], [(tr, te)])[None]
    return r["pred"][te] + mu, r["picks"][0]


def new_tally():
    return {"seen": 0, "large end": 0, "small end": 0, "gamma": {}, "alpha": {}, "scaling": {}}


def count_fits(tally, y, yhat, picks):
    """Stage 257's count: among the columns read above .02, those where W took its largest gamma or its largest alpha
    (the rule) and its smallest (described); every column's settings."""
    seen = column_r2(y, yhat) > W257.SEEN
    large = np.array([p[1] == W257.GAMMAS[-1] or p[2] == W257.ALPHAS[-1] for p in picks])
    small = np.array([p[1] == W257.GAMMAS[0] or p[2] == W257.ALPHAS[0] for p in picks])
    tally["seen"] += int(seen.sum())
    tally["large end"] += int((seen & large).sum())
    tally["small end"] += int((seen & small).sum())
    for p in picks:
        for key, value in (("scaling", p[0]), ("gamma", p[1]), ("alpha", p[2])):
            tally[key][str(value)] = tally[key].get(str(value), 0) + 1


# --- each box --------------------------------------------------------------------------------------------------------


def shared_box(box, codes, tr, te):
    """One box's six shared parts. codes: {(kind, seed): (T1-side, FLAIR-side)}, each (n, 32)."""
    parts, info = {}, {}
    for key, (t1, fl) in codes.items():
        parts[key], info[key] = shared_part(t1, fl, tr, te)
    return box, parts, info


def read_box(box, parts, tr, te, counts):
    """One box's reads. parts: {(kind, seed): shared part (n, kept)}. For each kind and source seed, one W read predicts
    the other two seeds' whole shared parts from the source's whole shared part. W chooses per column, so the first k
    columns of each target are exactly the matched read (amendment A2: the target cut to its first k directions, the
    predictor whole), and all columns are the whole read. Stage 221's reader (block_r2) chooses one setting per block, so
    it reads the matched and whole targets apart. Returns aggregates only: the matched width k; per kind, read and target
    seed the seed agreement A from W (the point and the resamples) and from stage 221's reader (the point); W's fits per
    kind and read. A kind is skipped when one of its codes keeps no direction; the matched read when k is 0."""
    import score221 as S221

    k = min(p.shape[1] for p in parts.values())
    out = {"box": box, "k": int(k), "W": {}, "old": {}, "tally": {}}
    for kind in KINDS:
        if min(parts[(kind, s)].shape[1] for s in SEEDS) == 0:
            continue
        got = {}
        for src in SEEDS:
            others = [t for t in SEEDS if t != src]
            pred, picks = w_predict(parts[(kind, src)], np.hstack([parts[(kind, t)] for t in others]), tr, te)
            at = 0
            for t in others:
                w = parts[(kind, t)].shape[1]
                for read, m in (("matched", k), ("whole", w)):
                    if m == 0:
                        continue
                    cols, y = slice(at, at + m), parts[(kind, t)][te][:, :m]
                    got[(read, src, t)] = unit_mean(y, pred[:, cols], counts)
                    count_fits(out["tally"].setdefault(f"{kind}|{read}", new_tally()), y, pred[:, cols], picks[cols])
                at += w
        for read in READS:
            if read == "matched" and k == 0:
                continue
            out["W"][f"{kind}|{read}"] = {f"s{t}": np.mean([got[(read, src, t)] for src in SEEDS if src != t], axis=0)
                                         for t in SEEDS}
            out["old"][f"{kind}|{read}"] = {
                f"s{t}": float(np.mean([S221.block_r2(parts[(kind, src)],
                                                      parts[(kind, t)][:, :k] if read == "matched" else parts[(kind, t)],
                                                      tr, te) for src in SEEDS if src != t]))
                for t in SEEDS}
    return out


# --- gates -----------------------------------------------------------------------------------------------------------


def rebuild_problems(info, s221, boxes):
    """G3: each trained seed's count of kept directions and first direction's held-out cross-scan correlation per box,
    against stage 221's saved values. A count may differ only where one of the box's directions lies within TIE_TOL of its
    keep threshold. Returns (problems, [(seed, box)] whose count differed at a near tie)."""
    import chart_check as C

    problems, ties = [], []
    for s in SEEDS:
        saved = s221["boxes"][str(s)]
        for b in boxes:
            mine, old = info[b][("trained", s)], saved[str(b)]
            if abs(mine["agreement"][0] - old["agreement"][0]) > FIRST_TOL:
                problems.append(f"s{s} box {b}: first direction {mine['agreement'][0]:.4f}, stage 221 "
                                f"{old['agreement'][0]:.4f}")
            if mine["kept"] != old["shared"]:
                near = any(abs(a - max(C.AGREE, z)) < TIE_TOL for a, z in zip(mine["agreement"], mine["null95"]))
                if near:
                    ties.append((s, b))
                else:
                    problems.append(f"s{s} box {b}: {mine['kept']} directions kept, stage 221 {old['shared']}")
    return problems, ties


def agreement_check(reads, s221, skip):
    """G4: stage 221's reader on the rebuilt trained whole shared parts, the mean over the six ordered seed pairs,
    against stage 221's saved seed agreement, in every box no seed charted (and none in `skip`). Returns (boxes
    checked, the largest difference, problems)."""
    charted = {int(b) for s in SEEDS for b, row in s221["boxes"][str(s)].items() if row.get("width_kind") == "chart"}
    checked, largest, problems = 0, 0.0, []
    for r in reads:
        b = r["box"]
        if b in charted or b in skip or str(b) not in s221["seed_agreement"] or "trained|whole" not in r["old"]:
            continue
        diff = abs(float(np.mean(list(r["old"]["trained|whole"].values()))) - s221["seed_agreement"][str(b)])
        checked, largest = checked + 1, max(largest, diff)
        if diff > AGREE_TOL:
            problems.append(f"box {b}: {diff:.4f}")
    return checked, largest, problems


# --- the rule and the described items --------------------------------------------------------------------------------


def seed_word(point, lo, hi):
    """One seed's word (amendment A3: a wide interval blocks only the small-change reading)."""
    if point >= MARGIN and lo > 0:
        return "more"
    if point <= -MARGIN and hi < 0:
        return "less"
    if hi - lo > WIDE:
        return "unresolved (interval wider than +-.05)"
    return "neither"


def verdict(per_seed):
    """R264's words from {seed: (point, low, high)}, amendments A1 and A3 included."""
    said = [seed_word(*v) for v in per_seed.values()]
    if said.count("more") >= 2:
        return "training raises seed agreement"
    if said.count("less") >= 2:
        return "training lowers seed agreement"
    if sum(w.startswith("unresolved") for w in said) >= 2:
        return "unresolved"
    return "training changes seed agreement by less than .05"


def grid_share(t):
    """The share of fits at the grid's large end among those read above .02; None (not judged) below MIN_FITS."""
    return float(t["large end"] / t["seen"]) if t["seen"] >= W257.MIN_FITS else None


def merge_tallies(reads):
    out = {}
    for r in reads:
        for key, t in r["tally"].items():
            o = out.setdefault(key, new_tally())
            for c in ("seen", "large end", "small end"):
                o[c] += t[c]
            for c in ("gamma", "alpha", "scaling"):
                for value, n in t[c].items():
                    o[c][value] = o[c].get(value, 0) + n
    return dict(sorted(out.items()))


def spread(values):
    v = np.asarray(values, dtype=np.float64)
    if not len(v):
        return None
    return {"median": round(float(np.median(v)), 4), "min": round(float(v.min()), 4), "max": round(float(v.max()), 4),
            "boxes": int(len(v))}


def summarise(reads, info, shares):
    """The rule and every described item, from the boxes' reads, the shared parts' info and the other-box shares."""
    boxes = [r["box"] for r in reads]
    used = [r for r in reads if r["k"] >= 1]
    tally = merge_tallies(reads)
    if not used:
        return {"rule R264": {"words": "unresolved: no box where every code shares something"}}
    per_seed = {}
    for s in SEEDS:
        diff = np.stack([r["W"]["trained|matched"][f"s{s}"] - r["W"]["twin|matched"][f"s{s}"] for r in used])
        per_seed[f"s{s}"] = interval(np.median(diff, axis=0))
    ends = {key: grid_share(t) for key, t in tally.items()}
    limited = [kind for kind in KINDS if (ends.get(f"{kind}|matched") or 0) > W257.GRID_END]
    said = verdict(per_seed)
    words = said + (" (grid-limited)" if limited else "")
    if len(reads) - len(used) > LEFT_OUT:
        words += f" in the {len(used)} boxes where every code shares something"
    rule = {"words": words, "words alone": said, "margin": MARGIN,
            "seeds (point, low, high)": per_seed, "each seed": {s: seed_word(*v) for s, v in per_seed.items()},
            "boxes in the rule": len(used), "boxes left out (a code keeps no direction)": len(reads) - len(used),
            "grid-limited by": limited}

    def pooled(rs, key):
        """The median over boxes of the mean over the three target seeds, point and resamples."""
        return interval(np.median([np.mean(list(r["W"][key].values()), axis=0) for r in rs], axis=0))

    whole_both = [r for r in reads if "trained|whole" in r["W"] and "twin|whole" in r["W"]]
    whole_ids = {r["box"] for r in whole_both}
    described = {
        "matched A, median over the rule's boxes of the mean over seeds": {k: pooled(used, f"{k}|matched") for k in KINDS},
        "whole A (the figure's measure), median over boxes": {k: pooled(whole_both, f"{k}|whole") for k in KINDS},
        "whole: d(s) per seed (widths not matched)": {
            f"s{s}": interval(np.median([r["W"]["trained|whole"][f"s{s}"] - r["W"]["twin|whole"][f"s{s}"]
                                         for r in whole_both], axis=0)) for s in SEEDS},
        "matched width k": {**spread([r["k"] for r in reads]),
                            "counts": {str(v): int(n) for v, n in zip(*np.unique([r["k"] for r in reads],
                                                                                 return_counts=True))}},
        "kept directions (not a number of latents)": {
            f"{kind} s{s}": spread([info[b][(kind, s)]["kept"] for b in boxes]) for kind in KINDS for s in SEEDS},
        "first direction's held-out cross-scan r, mean over seeds per box": {
            kind: spread([np.mean([info[b][(kind, s)]["agreement"][0] for s in SEEDS]) for b in boxes]) for kind in KINDS},
        "its shuffled-pairing 95th percentile, mean over seeds per box": {
            kind: spread([np.mean([info[b][(kind, s)]["null95"][0] for s in SEEDS]) for b in boxes]) for kind in KINDS},
        "other-box share (5 components of the other boxes' whole shared parts), mean over seeds per box": {
            kind: spread([np.mean([shares[(kind, s)][b] for s in SEEDS]) for b in boxes
                          if all(b in shares[(kind, s)] for s in SEEDS)]) for kind in KINDS},
        "share of the rule's boxes where training raises matched A by at least .05 / lowers it by as much": {
            "raises": round(float(np.mean([box_d(r, "matched") >= MARGIN for r in used])), 4) if used else None,
            "lowers": round(float(np.mean([box_d(r, "matched") <= -MARGIN for r in used])), 4) if used else None},
        "stage 221's reader (block_r2), median over boxes of the mean over seeds": {
            f"{kind}|{read}": round(float(np.median([np.mean(list(r["old"][f"{kind}|{read}"].values()))
                                                     for r in (used if read == "matched" else whole_both)])), 4)
            for kind in KINDS for read in READS},
        "stage 221's reader: matched d(s), the point": {
            f"s{s}": round(float(np.median([r["old"]["trained|matched"][f"s{s}"] - r["old"]["twin|matched"][f"s{s}"]
                                            for r in used])), 4) for s in SEEDS},
        "share of fits at the grid's large end (reads above .02; matched is the rule's)": ends,
        "W's fits": tally,
    }
    per_box = {}
    for r in reads:
        b = r["box"]
        per_box[str(b)] = {
            "k": r["k"], "kept": {f"{kind} s{s}": info[b][(kind, s)]["kept"] for kind in KINDS for s in SEEDS},
            "A (W, mean over seeds)": {key: round(float(np.mean([v[0] for v in r["W"][key].values()])), 4)
                                       for key in r["W"]},
            "A (stage 221's reader, mean over seeds)": {key: round(float(np.mean(list(v.values()))), 4)
                                                        for key, v in r["old"].items()},
            "d matched": round(box_d(r, "matched"), 4) if r["k"] >= 1 else None,
            "d whole": round(box_d(r, "whole"), 4) if b in whole_ids else None,
            "first r": {kind: round(float(np.mean([info[b][(kind, s)]["agreement"][0] for s in SEEDS])), 4)
                        for kind in KINDS},
            "other boxes": {kind: (round(float(np.mean([shares[(kind, s)][b] for s in SEEDS])), 4)
                                   if all(b in shares[(kind, s)] for s in SEEDS) else None) for kind in KINDS}}
    return {"rule R264": rule, "described": described, "boxes": per_box}


def box_d(r, read):
    """One box's A(trained) - A(twin), the point, averaged over the three seeds."""
    return float(np.mean([r["W"][f"trained|{read}"][f"s{s}"][0] - r["W"][f"twin|{read}"][f"s{s}"][0] for s in SEEDS]))


# --- the job ---------------------------------------------------------------------------------------------------------


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


class Job:
    def __init__(self, out, a):
        self.out, self.a, self.t0 = Path(out), a, time.time()
        self.report = {"stage": STAGE, "seed": SEED, "resamples": RESAMPLES,
                       "reader W": {"gammas": list(W257.GAMMAS), "alphas": list(W257.ALPHAS),
                                    "scalings": list(W257.SCALINGS)}}

    def save(self):
        self.report["seconds"] = round(time.time() - self.t0)
        text = json.dumps(self.report, indent=1)
        if "_S_" in text:
            self.out.write_text(json.dumps({"stage": STAGE, "stopped": "an ID-like string in the report"}) + "\n")
            raise SystemExit(f"stage {STAGE} stops: an ID-like string in the report")
        self.out.write_text(text + "\n")

    def stop(self, reason):
        keep = ("stage", "seed", "resamples", "reader W", "g1", "g2", "g5", "g3", "g4")
        self.report = {k: v for k, v in self.report.items() if k in keep}
        self.report["stopped"] = reason
        self.save()
        raise SystemExit(f"stage {STAGE} stops: {reason}")

    def note(self, text):
        print(f"{text} ({time.time() - self.t0:.0f} s)", flush=True)

    def inputs(self):
        """G1, G2 and G5. Returns (rows tr, rows te, stage 221's report, the codes {(kind, seed): (T1-side, FLAIR-side)},
        each (n, boxes, 32))."""
        import score221 as S221

        a = self.a
        files = {FILES[kind].format(s): Path(a.trained if kind == "trained" else a.twins) / FILES[kind].format(s)
                 for kind in KINDS for s in SEEDS}
        files["score221.json"] = Path(a.stage221)
        missing = [str(p) for p in files.values() if not p.is_file()]
        if missing:
            self.stop(f"G1: missing {missing[0]}")
        sums = {k: sha256(p) for k, p in files.items()}
        self.report["g1"] = {"sha256": {k: v[:12] for k, v in sums.items()}, "stand-in": a.stand_in,
                             "reader W": reader_digest()[:12]}
        if reader_digest() != READER_SHA:
            self.stop("G1: core257.read or W's settings are not the ones the rules name")
        if not a.stand_in:
            off = [k for k, v in sums.items() if v != EXPECT_SHA[k]]
            if off:
                self.stop(f"G1: {off[0]} is not the file the rules name (sha256 {sums[off[0]][:12]})")
        try:
            s221 = json.loads(files["score221.json"].read_text())
        except (OSError, ValueError) as e:
            self.stop(f"G1: stage 221's report cannot be read ({e!r})")
        if "stopped" in s221 or (s221.get("codes") or {}).get("length") != "160k":
            self.stop("G1: stage 221's report did not read the 160,000-step codes")
        codes, tr, te, ids = {}, None, None, None
        for kind in KINDS:
            for s in SEEDS:
                path = files[FILES[kind].format(s)]
                try:
                    t1, fl, tr_s, te_s, ids_s = S221.load_export(path, a.bank)
                    meta = json.loads(str(np.load(path)["meta"]))
                except (ValueError, OSError, KeyError) as e:
                    self.stop(f"G1: {kind} s{s}: {e}")
                if ids is None:
                    tr, te, ids = tr_s, te_s, ids_s
                elif not (np.array_equal(ids, ids_s) and np.array_equal(tr, tr_s)):
                    self.stop(f"G1: {kind} s{s} holds other people")
                if t1.shape[1:] != fl.shape[1:] or t1.shape[2] != UNITS:
                    self.stop(f"G1: {kind} s{s}'s codes are {t1.shape[1:]} and {fl.shape[1:]}, not (boxes, {UNITS})")
                if (meta.get("untrained") is not (kind == "twin") or meta.get("seed") != s
                        or (kind == "twin" and ("stage213" not in str(meta.get("run")) or
                                                Path(str(meta.get("run"))).name != f"s{s}"))):
                    self.stop(f"G1: {kind} s{s}'s saved description is not {kind} seed {s}"
                              + (" from stage 213's run" if kind == "twin" else "") + f": {meta}")
                codes[(kind, s)] = (t1, fl)
        n_boxes = codes[("trained", SEEDS[0])][0].shape[1]
        sizes = (len(tr), len(te))
        if len({c[0].shape[1] for c in codes.values()}) != 1:
            self.stop("G1: the codes have different numbers of boxes")
        if not all(len(s221["boxes"][str(s)]) == n_boxes for s in SEEDS):
            self.stop(f"G1: stage 221's report has not {n_boxes} boxes per seed")
        if not a.stand_in:
            bank_sizes = tuple(len(np.load(Path(a.bank) / f"{sp}_ids.npy", allow_pickle=True)) for sp in SPLITS)
            if bank_sizes != EXPECT_SIZES or n_boxes != BOXES:
                self.stop(f"G1: {bank_sizes} people and {n_boxes} boxes, not {EXPECT_SIZES} and {BOXES}")
        self.report["g1"].update({"people": {"fitting": int(sizes[0]), "read": int(sizes[1])}, "boxes": int(n_boxes)})
        flat = []
        for (kind, s), views in codes.items():
            for view, x in zip(("T1-side", "FLAIR-side"), views):
                sd = x[tr].std(0)
                if not (sd > CONSTANT).all():
                    b, u = np.argwhere(~(sd > CONSTANT))[0]
                    flat.append(f"{kind} s{s} {view} box {b} unit {u}")
        self.report["g2"] = {"constant units": len(flat)}
        if flat:
            self.stop(f"G2: {len(flat)} units constant on the training people (first: {flat[0]})")
        same = [f"s{s}" for s in SEEDS if any(np.array_equal(codes[("trained", s)][v], codes[("twin", s)][v])
                                              for v in range(2))]
        self.report["g5"] = {"twins equal to their trained code": same}
        if same:
            self.stop(f"G5: the twin of {same[0]} equals its trained code")
        self.note(f"G1, G2, G5: {sizes[0]} fitting people, {sizes[1]} read people, {n_boxes} boxes, six codes")
        return tr, te, s221, codes


def run(out, a):
    from joblib import Parallel, delayed

    import score221 as S221

    job = Job(out, a)
    tr, te, s221, codes = job.inputs()
    n_boxes = codes[("trained", SEEDS[0])][0].shape[1]
    boxes = list(range(n_boxes))
    got = Parallel(n_jobs=a.jobs, backend="loky", max_nbytes=None)(
        delayed(shared_box)(b, {key: (c[0][:, b], c[1][:, b]) for key, c in codes.items()}, tr, te) for b in boxes)
    del codes
    parts = {b: p for b, p, _ in got}
    info = {b: i for b, _, i in got}
    del got
    problems, ties = rebuild_problems(info, s221, boxes)
    job.report["g3"] = {"box-seeds": len(boxes) * len(SEEDS), "problems": len(problems),
                        "counts differing at a near tie": [f"s{s} box {b}" for s, b in ties]}
    if problems:
        job.stop(f"G3: {len(problems)} trained box-seeds do not rebuild stage 221's (first: {problems[0]})")
    job.note(f"G3: the trained shared parts rebuild stage 221's ({len(ties)} counts differ at a near tie)")
    counts = counts_matrix(len(te))
    reads = Parallel(n_jobs=a.jobs, backend="loky", max_nbytes=None)(
        delayed(read_box)(b, parts[b], tr, te, counts) for b in boxes)
    checked, largest, problems = agreement_check(reads, s221, {b for _, b in ties})
    job.report["g4"] = {"boxes checked": checked, "largest difference": largest, "problems": len(problems)}
    if problems or checked < MIN_G4 * n_boxes:
        job.stop(f"G4: stage 221's seed agreement does not rebuild in {len(problems)} of {checked} boxes checked"
                 + (f" (first: {problems[0]})" if problems else f" (fewer than {MIN_G4:.0%} of the boxes checked)"))
    job.note(f"G4: stage 221's seed agreement rebuilds in {checked} boxes (largest difference {largest:.1e})")
    shares = {}
    for kind in KINDS:
        for s in SEEDS:
            blocks = {b: parts[b][(kind, s)] for b in boxes if parts[b][(kind, s)].shape[1] > 0}
            shares[(kind, s)] = S221.global_shares(blocks, tr, te, a.jobs)
    job.note("other-box shares read")
    job.report.update(summarise(reads, info, shares))
    job.save()
    job.note(f"R264: {job.report['rule R264']['words']}")


# --- the rules text --------------------------------------------------------------------------------------------------


def fmt(x):
    return f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]"


def rules_text(path, summary=None):
    rep = json.loads(Path(path).read_text())
    if "stopped" in rep:
        lines = [f"== Stage {STAGE}: stopped: {rep['stopped']}"]
    else:
        g1, g3, g4 = rep["g1"], rep["g3"], rep["g4"]
        rule, d = rep["rule R264"], rep["described"]
        lines = [f"== Stage {STAGE}: {g1['people']['fitting']} fitting people, {g1['people']['read']} read people, "
                 f"{g1['boxes']} boxes; G1 {'stand-in' if g1['stand-in'] else 'the files the rules name'}; G2, G5 passed; "
                 f"G3 rebuilt ({len(g3['counts differing at a near tie'])} near ties); G4 {g4['boxes checked']} boxes, "
                 f"largest difference {g4['largest difference']:.1e}",
                 f"rule R264: {rule['words'].upper()} (margin {rule['margin']:.2f}): "
                 + ", ".join(f"{s} {fmt(v)} {rule['each seed'][s]}" for s, v in rule["seeds (point, low, high)"].items())
                 + f"; {rule['boxes in the rule']} boxes (left out {rule['boxes left out (a code keeps no direction)']})"
                 + (f"; grid-limited by {rule['grid-limited by']}" if rule["grid-limited by"] else "")]
        m = d["matched A, median over the rule's boxes of the mean over seeds"]
        k = d["matched width k"]
        lines.append(f"-- matched A: trained {m['trained'][0]:.3f}, twins {m['twin'][0]:.3f}; k median {k['median']:g} "
                     f"({k['min']:g}-{k['max']:g})")
        w = d["whole A (the figure's measure), median over boxes"]
        kept = d["kept directions (not a number of latents)"]
        lines.append(f"-- whole A (the figure's measure): trained {w['trained'][0]:.3f}, twins {w['twin'][0]:.3f}; kept "
                     "directions, median: " + ", ".join(f"{c} {v['median']:g}" for c, v in kept.items()))
        r1 = d["first direction's held-out cross-scan r, mean over seeds per box"]
        nl = d["its shuffled-pairing 95th percentile, mean over seeds per box"]
        ob = d["other-box share (5 components of the other boxes' whole shared parts), mean over seeds per box"]
        lines.append(f"-- first direction r: trained {r1['trained']['median']:.3f}, twins {r1['twin']['median']:.3f} "
                     f"(shuffled {nl['trained']['median']:.3f}, {nl['twin']['median']:.3f}); other-box share: trained "
                     f"{ob['trained']['median']:.3f}, twins {ob['twin']['median']:.3f}")
        old = d["stage 221's reader: matched d(s), the point"]
        lines.append("-- stage 221's reader, matched d(s): " + ", ".join(f"{s} {v:+.3f}" for s, v in old.items()))
    text = "\n".join(lines) + "\n"
    if summary:
        Path(summary).write_text(text)
    print(text, end="")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rules")
    r.add_argument("path")
    r.add_argument("--summary")
    s = sub.add_parser("run")
    s.add_argument("out")
    for opt in ("bank", "trained", "twins", "stage221"):
        s.add_argument(f"--{opt}", required=True)
    s.add_argument("--jobs", type=int, default=16)
    s.add_argument("--stand-in", action="store_true")
    a = p.parse_args(sys.argv[1:] if argv is None else argv)
    if a.cmd == "rules":
        rules_text(a.path, a.summary)
    else:
        run(a.out, a)


if __name__ == "__main__":
    main()

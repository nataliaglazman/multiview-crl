"""Stage 261 (rules in causal/stage261/NOTES.md, written 18 Dec 12:18 before this code): measured the way Yao et al.
define content (what the T1 and FLAIR scans share: all of it, nothing else), do stage 218's per-box codes capture it
better than CCA at the same width, and are they complete and clean?

Per box, on the people the codes never saw, with everything fitted on their training people:
    P   shared read: the share of the other scan's 64 components a representation predicts (reader W)
    G   completeness gap: P(the representation beside the box's own 64 components) - P(the representation)
    Q   cleanliness: the R2 of the representation's units predicted from the other scan's 64 components, averaged
Representations, each scan's side: the code (seeds 42, 1, 2), CCA (32), PCA-32, and the own 64 components (P only).
Rules, pooled over the 256 boxes and both sides, two of three seeds: R1 P(code) - P(CCA); R2 G(code); R3 Q(code) - Q(CCA).
Amendment A1 (19 Dec, before any ADNI read): each rule reads only the outcome curvature cannot produce ("the training
adds", "complete", "cleaner than CCA") at m .025, otherwise "not decidable". Gates, each stops the job with no reads: G0
the margins file is the full noise check's (A1 rests on it; its margins are reported, not used); G1 the inputs are the ones stage 257 read; G2 CCA's identities; G3 finite, stated widths; G4 the
fitting people are the training split and the read people val and test.

    python score261.py run OUT.json --bank BANK --parcels PARCELS212.NPZ --exports DIR --margins MARGINS.json [--jobs 30]
                                    [--stand-in]
    python score261.py rules OUT.json [--summary TXT]

--stand-in (the PC test only): the checksums of G0 and G1 and the split sizes are not required. Everything written to OUT.json is an
aggregate over people.
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

import core261 as K

STAGE, SET, BOXES = 261, "GEO256", 256
SEEDS = (42, 1, 2)
SPLITS = ("train", "val", "test")
SIDES = ("T1", "FLAIR")
VIEWS = {"T1": "t1", "FLAIR": "flair"}
REPS = ("cca", "pca32") + tuple(f"s{s}" for s in SEEDS)
EXPECT_SIZES = (1121, 275, 156)
EXPECT_SHA = {  # the files stage 257 read (18 Dec, burden-s257-a)
    "s42_160k.npz": "abfed378303b74577e3548c3d5bea11e500b265057781d3abd88ff9eb4e1ad08",
    "s1_160k.npz": "ceaa250c17331f17f21e39d9bb1a7434eb92812ff343d1af12d22916c18265f5",
    "s2_160k.npz": "6d1315225163b00b33311a7595a3b20ec409ef22d5e9c5fb4a52da6cc8d63c24",
    "parcels212.npz": "9d7f0db991398fbe1ac36798ebb1420d693f987ba123fabb3429bed405adc4c6",
}
USES = {"R1": (("P", "code"), ("P", "cca")), "R2": (("P", "code"), ("PG", "code")), "R3": (("Q", "code"), ("Q", "cca"))}


# --- one box ---------------------------------------------------------------------------------------------------------


def read_box(box, t_vox, f_vox, codes, tr, te, counts):
    """One box. t_vox, f_vox: (n, voxels), every person's T1 and FLAIR voxels of the box; codes: {seed: (T1-side code,
    FLAIR-side code)}, each (n, 32). Returns aggregates only: for every measure, side and representation the point and
    the resampled values (counts' rows), and the fits at the grid's end."""
    import region_adni as R

    for name, x in (("T1 voxels", t_vox), ("FLAIR voxels", f_vox)):
        if not np.isfinite(x).all():
            return {"box": box, "bad": f"{name} are not finite"}
    t, f = R.pcs(t_vox[tr], t_vox), R.pcs(f_vox[tr], f_vox)
    blocks = {"T1 components": (t, K.K64), "FLAIR components": (f, K.K64)}
    blocks.update({f"s{s} {side}": (c[i], K.WIDTH) for s, c in codes.items() for i, side in enumerate(SIDES)})
    for name, (x, w) in blocks.items():
        if not np.isfinite(x).all():
            return {"box": box, "bad": f"{name} is not finite"}
        if x.shape[1] != w:
            return {"box": box, "bad": f"{name} is {x.shape[1]} wide, not {w}"}
    vt, vf, rho = K.cca(t, f, tr)
    reps = {"T1": {"cca": vt, "pca32": t[:, :K.WIDTH], **{f"s{s}": c[0] for s, c in codes.items()}},
            "FLAIR": {"cca": vf, "pca32": f[:, :K.WIDTH], **{f"s{s}": c[1] for s, c in codes.items()}}}
    out = {"box": box, "cca_dev": K.cca_check(vt, vf, rho, tr), "rho": rho.tolist(), "seeds": {}, "cross": {}}
    out.update(K.measures(t, f, reps, tr, te, counts))
    for side in SIDES:
        seeds = [f"s{s}" for s in codes]
        for i in seeds:
            others = [j for j in seeds if j != i]
            zs = [K.standardized(reps[side][j], tr)[0] for j in others]
            (q, _), _ = K.predict(reps[side][i], None, np.hstack(zs), tr, te)
            at = 0
            for j, zj in zip(others, zs):
                out["seeds"][f"{side}|{i}|{j}"] = K.unit_mean(zj[te], q[:, at:at + zj.shape[1]], counts)
                at += zj.shape[1]
    for s in codes:
        for a, b in (("T1", "FLAIR"), ("FLAIR", "T1")):
            zb = K.standardized(reps[b][f"s{s}"], tr)[0]
            (q, _), _ = K.predict(reps[a][f"s{s}"], None, zb, tr, te)
            out["cross"][f"s{s}|{a}"] = K.unit_mean(zb[te], q, counts)
    return out


# --- pooling and the rules -------------------------------------------------------------------------------------------


def pooled(results, measure, rep, side=None):
    """The mean over boxes (and over both sides when side is None) of a measure's point and resampled values."""
    sides = SIDES if side is None else (side,)
    return np.mean([r[measure][f"{s}|{rep}"] for r in results for s in sides], axis=0)


def summarise(results, margins, seeds=SEEDS):
    """Every pooled number, the three rules and the described items, from read_box's results."""
    codes = [f"s{s}" for s in seeds]
    reps = ("cca", "pca32") + tuple(codes)
    table = {m: {str(side): {r: K.interval(pooled(results, m, r, side)) for r in (("own",) + reps if m == "P" else reps)}
                 for side in (None, *SIDES)} for m in ("P", "PG", "Q")}
    gap = {r: K.interval(pooled(results, "PG", r) - pooled(results, "P", r)) for r in reps}
    comps = {"R1": {c: K.interval(pooled(results, "P", c) - pooled(results, "P", "cca")) for c in codes},
             "R2": {c: gap[c] for c in codes},
             "R3": {c: K.interval(pooled(results, "Q", c) - pooled(results, "Q", "cca")) for c in codes}}
    tally = K.merge_tally([r["tally"] for r in results])
    ends = {k: K.grid_share(v["seen"], v["large end"]) for k, v in tally.items()}
    rules = {}
    for rule, uses in USES.items():
        limited = [f"{kind} {rep}" for kind, which in uses for rep in (codes if which == "code" else [which])
                   if (ends.get(f"{kind}|{rep}") or 0) > K.GRID_END]
        said = K.words_a1(rule, comps[rule])
        rules[rule] = {"words": "grid-limited" if limited else said, "words if not grid-limited": said,
                       "margin": K.ONE_SIDED, "amendment": "A1, one-sided", "noise check margin (not used)": margins[rule],
                       "grid-limited by": limited, "seeds": comps[rule]}
    side_alone = {side: {c: {"P - CCA": K.interval(pooled(results, "P", c, side) - pooled(results, "P", "cca", side)),
                             "Q - CCA": K.interval(pooled(results, "Q", c, side) - pooled(results, "Q", "cca", side))}
                         for c in codes} for side in SIDES}
    pairs = sorted(results[0]["seeds"]) if results[0]["seeds"] else []
    seed_agree = {p: K.interval(np.mean([r["seeds"][p] for r in results], axis=0)) for p in pairs}
    every = [r["seeds"][p] for r in results for p in pairs]
    cross = {k: K.interval(np.mean([r["cross"][k] for r in results], axis=0)) for k in sorted(results[0]["cross"])}
    boxes = {}
    for r in results:
        point = {m: {k: float(v[0]) for k, v in r[m].items()} for m in ("P", "PG", "Q")}
        mean = lambda m, rep: np.mean([point[m][f"{s}|{rep}"] for s in SIDES])  # noqa: E731
        boxes[r["box"]] = {"P own": round(float(mean("P", "own")), 4), "P cca": round(float(mean("P", "cca")), 4),
                           **{c: {"d1": round(float(mean("P", c) - mean("P", "cca")), 4),
                                  "g": round(float(mean("PG", c) - mean("P", c)), 4),
                                  "d3": round(float(mean("Q", c) - mean("Q", "cca")), 4)} for c in codes}}
    return {
        "rules": rules,
        "pooled (point, low, high); 'None' = both sides": table,
        "completeness gap G per representation": gap,
        "each side alone": side_alone,
        "seed agreement": {"all pairs": K.interval(np.mean(every, axis=0)) if every else None, "pairs": seed_agree},
        "cross-scan agreement (the side named predicts the other)": cross,
        "canonical correlations, mean over boxes": np.mean([r["rho"] for r in results], axis=0).round(4).tolist(),
        "constant units dropped": int(sum(r["dropped"] for r in results)),
        "share of fits at the grid's large end (reads above .02; the rule)": ends,
        "W's fits (reads above .02 at each end; every fit's settings)": tally,
        "boxes": boxes,
    }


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
        self.report = {"stage": STAGE, "seed": K.SEED, "resamples": K.RESAMPLES,
                       "reader W": {"gammas": list(K.GAMMAS), "alphas": list(K.C.ALPHAS), "scalings": list(K.C.SCALINGS),
                                    "weights of the second block": [w[2] for w in K.WEIGHTS]}}

    def save(self):
        self.report["seconds"] = round(time.time() - self.t0)
        text = json.dumps(self.report, indent=1)
        if "_S_" in text:
            self.out.write_text(json.dumps({"stage": STAGE, "stopped": "an ID-like string in the report"}) + "\n")
            raise SystemExit(f"stage {STAGE} stops: an ID-like string in the report")
        self.out.write_text(text + "\n")

    def stop(self, reason):
        self.report = {k: v for k, v in self.report.items() if k in ("stage", "seed", "resamples", "reader W", "g0", "g1")}
        self.report["stopped"] = reason
        self.save()
        raise SystemExit(f"stage {STAGE} stops: {reason}")

    def note(self, text):
        print(f"{text} ({time.time() - self.t0:.0f} s)", flush=True)

    def margins(self):
        """G0: the full noise check's margins file, the one amendment A1 rests on (its margins reported, not used)."""
        path = Path(self.a.margins)
        try:
            rep = json.loads(path.read_text())
            m = {r: float(rep["margins"][r]) for r in USES}
        except (OSError, KeyError, ValueError, TypeError) as e:
            self.stop(f"G0: the margins file cannot be read ({e!r})")
        self.report["g0"] = {"margins": m, "file sha256": sha256(path)[:12]}
        plan = rep.get("plan") or {}
        if rep.get("quick") is not False or rep.get("worlds") != 18 or (plan.get("n_fit"), plan.get("n_read"),
                                                                          plan.get("boxes")) != (1121, 431, 8):
            self.stop("G0: the margins file is not the full noise check's (18 worlds of 1,121 and 431 people, 8 boxes)")
        if not self.a.stand_in and self.report["g0"]["file sha256"] != K.MARGINS_SHA:
            self.stop(f"G0: the margins file is not the one amendment A1 rests on (sha256 {K.MARGINS_SHA})")
        return m

    def inputs(self):
        """G1 and G4: the bank's ids per split, every export in the bank's order and finite, the checksums. Returns
        (split sizes, the codes {seed: (T1-side, FLAIR-side), each (n, boxes, 32)})."""
        a, bank = self.a, Path(self.a.bank)
        ids = {sp: np.load(bank / f"{sp}_ids.npy", allow_pickle=True).astype(str) for sp in SPLITS}
        sizes = tuple(len(ids[sp]) for sp in SPLITS)
        files = {f"s{s}_160k.npz": Path(a.exports) / f"s{s}_160k.npz" for s in SEEDS}
        files["parcels212.npz"] = Path(a.parcels)
        missing = [str(p) for p in files.values() if not p.is_file()]
        if missing:
            self.stop(f"G1: missing {missing[0]}")
        sums = {k: sha256(p) for k, p in files.items()}
        self.report["g1"] = {"split sizes": sizes, "sha256": {k: v[:12] for k, v in sums.items()}, "stand-in": a.stand_in}
        if not a.stand_in:
            off = [k for k, v in sums.items() if v != EXPECT_SHA[k]]
            if off:
                self.stop(f"G1: {off[0]} is not the file stage 257 read")
            if sizes != EXPECT_SIZES:
                self.stop(f"G1: the bank's splits are {sizes}, not {EXPECT_SIZES}")
        if set(ids["train"]) & (set(ids["val"]) | set(ids["test"])):
            self.stop("G4: someone is in both the training split and the read splits")
        codes = {}
        for s in SEEDS:
            z = np.load(files[f"s{s}_160k.npz"], allow_pickle=True)
            for sp in SPLITS:
                if f"{sp}_ids" not in z.files or list(z[f"{sp}_ids"].astype(str)) != list(ids[sp]):
                    self.stop(f"G1: s{s}'s {sp} people are not the bank's, in its order")
            views = []
            for view in ("t1", "flair"):
                parts = []
                for sp in SPLITS:
                    if f"{sp}_{view}" not in z.files:
                        self.stop(f"G1: s{s} has no {sp} {view} codes")
                    x = z[f"{sp}_{view}"]
                    if x.shape != (len(ids[sp]), BOXES, K.WIDTH) or not np.isfinite(x).all():
                        self.stop(f"G1: s{s}'s {sp} {view} codes are {x.shape}, not {(len(ids[sp]), BOXES, K.WIDTH)}, "
                                  "or not finite")
                    parts.append(x)
                views.append(np.concatenate(parts).astype(np.float64))
            codes[s] = tuple(views)
        self.note(f"G1, G4: {sizes[0]} fitting people, {sizes[1] + sizes[2]} read people; the codes are in the bank's order")
        return sizes, codes

    def boxes(self, n_boxes):
        import score212 as SC2

        p = np.load(self.a.parcels)
        labels, domain = p[SET], p["domain"].astype(bool)
        named = SC2.parcel_names(SET, labels)
        if len(named) != n_boxes:
            self.stop(f"G1: {len(named)} boxes in the map, {n_boxes} in the codes")
        return labels[domain], domain, named


def run(out, a):
    from joblib import Parallel, delayed

    import score223 as SC3

    job = Job(out, a)
    margins = job.margins()
    sizes, codes = job.inputs()
    flat, domain, named = job.boxes(codes[SEEDS[0]][0].shape[1])
    tr, te = np.arange(sizes[0]), np.arange(sizes[0], sum(sizes))
    vox = {}
    for side, key in VIEWS.items():
        d = SC3.masked_voxels(a.bank, domain, key)
        vox[side] = np.concatenate([d[sp] for sp in SPLITS])
        del d
    job.note(f"{len(named)} boxes; both scans' voxels in memory")
    counts = K.counts_matrix(len(te))

    def tasks():
        for i, (c, v) in enumerate(named.items()):
            at = np.flatnonzero(flat == v)
            yield c, vox["T1"][:, at], vox["FLAIR"][:, at], {s: (x[0][:, i], x[1][:, i]) for s, x in codes.items()}

    got = Parallel(n_jobs=a.jobs, backend="loky", max_nbytes=None)(
        delayed(read_box)(c, tv, fv, cd, tr, te, counts) for c, tv, fv, cd in tasks())
    bad = [f"{r['box']}: {r['bad']}" for r in got if "bad" in r]
    if bad:
        job.stop(f"G3: {bad[0]} ({len(bad)} boxes)")
    dev = max(r["cca_dev"] for r in got)
    job.report["g2"] = {"boxes": len(got), "largest deviation": dev}
    if not dev <= K.CCA_TOL:
        job.stop(f"G2: CCA's identities are off by {dev:.1e} ({max(got, key=lambda r: r['cca_dev'])['box']})")
    job.note(f"{len(got)} boxes read; G2: CCA's identities within {dev:.1e}")
    job.report["people"] = {"fitting": int(sizes[0]), "read": int(len(te))}
    job.report.update(summarise(got, margins))
    job.save()
    job.note("; ".join(f"{k}: {v['words']}" for k, v in job.report["rules"].items()))


# --- the rules text --------------------------------------------------------------------------------------------------


def fmt(x):
    return f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]"


def rules_text(path, summary=None):
    rep = json.loads(Path(path).read_text())
    if "stopped" in rep:
        lines = [f"== Stage {STAGE}: stopped: {rep['stopped']}"]
    else:
        g = rep["g1"]
        lines = [f"== Stage {STAGE}: {rep['people']['fitting']} fitting people, {rep['people']['read']} read people; "
                 f"G0 noise-check margins (amendment A1: reported, not used) {rep['g0']['margins']}; G1 {'stand-in' if g['stand-in'] else 'the files stage 257 read'}; "
                 f"G2 {rep['g2']['largest deviation']:.1e}; G3, G4 passed"]
        t = rep["pooled (point, low, high); 'None' = both sides"]
        for m, name in (("P", "shared read P"), ("Q", "cleanliness Q")):
            lines.append(f"-- {name}, both sides: " + "; ".join(f"{r} {v[0]:.3f}" for r, v in t[m]["None"].items()))
        lines.append("-- completeness gap G: " + "; ".join(f"{r} {fmt(v)}" for r, v in
                                                            rep["completeness gap G per representation"].items()))
        for k, v in rep["rules"].items():
            lines.append(f"rule {k}: {v['words'].upper()} (A1, one-sided margin {v['margin']:.3f}): "
                         + ", ".join(f"{s} {fmt(x)}" for s, x in v["seeds"].items())
                         + (f"; grid-limited by {v['grid-limited by']}" if v["grid-limited by"] else ""))
        sa = rep["seed agreement"]["all pairs"]
        lines.append(f"-- seed agreement (described): {fmt(sa) if sa else 'none'}; cross-scan agreement: "
                     + "; ".join(f"{k} {v[0]:.3f}" for k, v in rep["cross-scan agreement (the side named predicts the other)"].items()))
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
    for opt in ("bank", "parcels", "exports", "margins"):
        s.add_argument(f"--{opt}", required=True)
    s.add_argument("--jobs", type=int, default=30)
    s.add_argument("--stand-in", action="store_true")
    a = p.parse_args(sys.argv[1:] if argv is None else argv)
    if a.cmd == "rules":
        rules_text(a.path, a.summary)
    else:
        run(a.out, a)


if __name__ == "__main__":
    main()

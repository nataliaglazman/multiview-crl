"""Stage 167's synthetic reading: rules L167, P167, D167 and W167 (HANDOFF section 6, written 9 Dec about 10:40, before
any of this code and before any run), and the described measures. Labels only score.

Everything stage 166 defined is reused from its score.py, loaded from its file and unchanged: the 57 entries (each
(parcel, factor) with step A's unique R2 >= .30 in both views), the readout (stage 145's C1: kernel R2 of the factor's
unique part from the parcel's block), held (>= .70 of u in both views), a run passing (>= 90% of the entries held,
including every burden and ventricle entry), the shift drop, T166's verdict, the curves and the described measures.

Arms, seeds 166-170: A (stage 166's trainer, 40,000 steps) and B (the same with --parcel-batches). Exports per run, in
EXPORT_DIR as {arm}_s{seed}_{kind}.npz: trained (step 40,000), at20000 (the step-20,000 checkpoint), untrained (the
floor) and shifttag2 (trained, test subjects moved by stage 165's tag-2 shifts).

  L167 (A) and P167 (B): 4 or 5 of 5 runs pass: yes; 2 or fewer: no; 3: unresolved; marked when the floors hold >= 50%.
  D167: held entries, B minus A at 40,000, paired by seed: B above A in >= 4 seeds and median >= +5: parcel batches add;
        B below A in >= 4 seeds and median <= -5: they cost; |median| <= 2: no difference; otherwise unresolved.
  W167: each block's TwoNN width (stage 166's described measure), median over blocks and views per run, median over
        seeds: B - A >= +1.0: parcel batches widen the blocks; |B - A| < .5: they do not; otherwise unresolved.

    python score.py score OUT_JSON EXPORT_DIR [--seeds 166 167 168 169 170] [--jobs 6] [--runs DIR] [--no-described]
    python score.py rules OUT_JSON [--summary TXT]
"""

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STAGE166 = HERE.parent / "stage166"
_spec = importlib.util.spec_from_file_location("score166", STAGE166 / "score.py")
S6 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S6)  # also puts stage 137, 96, 145 and 165 and the stage folder's root on sys.path

SEEDS = (166, 167, 168, 169, 170)
ARMS = ("a", "b")
ARM_NAMES = {"a": "A, long", "b": "B, parcel batches"}
KINDS = ("trained", "at20000", "untrained", "shifttag2")
RUN_PREFIX = {
    "a": "ssl_geo16_restail_t104_causal_nofield_fixedpos_codebatch_c8x16_40k_a100",
    "b": "ssl_geo16pb_restail_t104_causal_nofield_fixedpos_codebatch_c8x16_40k_a100",
}
D_ADD, D_SAME = 5, 2
W_WIDEN, W_SAME = 1.0, 0.5
MATCHED = 8  # the matched-width baseline: each parcel's top 8 principal components
RELAXED_DROP = "g09|burden"  # the lesion's fixed site (27, 22, 37) lies in g10, on g09's border


def export_path(folder, arm, seed, kind):
    return Path(folder) / f"{arm}_s{seed}_{kind}.npz"


def verdict_runs(passed, runs):
    """L167 and P167: stage 166's thresholds on the number of passing runs."""
    if runs != 5:
        return "not read (the rule needs 5 runs)"
    if passed >= S6.PASS_RUNS:
        return "yes: each parcel's content as a block"
    if passed <= S6.FAIL_RUNS:
        return "no"
    return "unresolved"


def verdict_d167(diffs):
    """diffs: B minus A held entries per seed (5 pairs)."""
    if len(diffs) != 5:
        return "not read (the rule needs 5 pairs)"
    med = float(np.median(diffs))
    if sum(d > 0 for d in diffs) >= 4 and med >= D_ADD:
        return "parcel batches add"
    if sum(d < 0 for d in diffs) >= 4 and med <= -D_ADD:
        return "parcel batches cost"
    if abs(med) <= D_SAME:
        return "no difference"
    return "unresolved"


def verdict_w167(width_a, width_b, runs=5):
    """Medians over seeds of each run's median block width; read with 5 runs in each arm, as the other rules."""
    if runs != 5:
        return "not read (the rule needs 5 runs in each arm)"
    diff = width_b - width_a
    if diff >= W_WIDEN:
        return "parcel batches widen the blocks"
    if abs(diff) < W_SAME:
        return "they do not widen the blocks"
    return "unresolved"


def relaxed_passes(held):
    """A run's pass with g09|burden left out of the must entries (described only)."""
    rest = {k: v for k, v in held.items() if k != RELAXED_DROP}
    must = [k for k in rest if k.split("|")[1] in S6.MUST]
    return bool(sum(rest.values()) >= math.ceil(S6.RUN_HOLDS * len(rest)) and all(rest[k] for k in must))


def block_widths(path, z):
    """Each block's TwoNN width per view (stage 166's described measure, alone)."""
    import intrinsic_dimension

    meta, codes = S6.load_blocks(path, z)
    return str(path), {v: {c: float(intrinsic_dimension.two_nn(S6.G.standardized(codes[v][:, lo:hi])))
                           for c, (lo, hi) in meta["blocks"].items()} for v in S6.VIEWS}


def run_width(widths):
    return float(np.median([w for v in S6.VIEWS for w in widths[v].values()]))


def component_features(view, masks):
    """Stage 166's component_features (stage 165's A0: 64 components, unmoved and moved) plus the matched-width
    baseline: the top 8 components fitted on unmoved training subjects."""
    import crop_readout as R

    key_ = S6.G.VIEWS[view]
    train = np.load(S6.G.BANK / f"train_{key_}.npy", mmap_mode="r")
    held = np.load(S6.G.BANK / f"test_{key_}.npy", mmap_mode="r")
    zeros_tr, zeros_he = np.zeros((len(train), 3), int), np.zeros((len(held), 3), int)
    feats = {}
    for cond, (s_tr, s_he) in {"unmoved": (zeros_tr, zeros_he),
                               "moved": (R.shifts(len(train), tag=1), R.shifts(len(held), tag=2))}.items():
        x_tr, x_he = S6.gather_all(train, s_tr, masks), S6.gather_all(held, s_he, masks)
        for c in masks:
            feats[(c, cond)] = R.components(x_tr[c], x_he[c], R.COMPONENTS["A0"])
            if cond == "unmoved":
                feats[(c, "matched")] = R.components(x_tr[c], x_he[c], MATCHED)
    return view, feats


def parcel_losses(run):
    """The last record's per-parcel loss and cross-view r, from the run's report.json."""
    report = json.loads((Path(run) / "report.json").read_text())
    last = report["history"][-1]
    return {"step": last["step"], "loss": {k: float(v) for k, v in last["loss"].items()},
            "cross_view_r": last["test"]["cross_view_r"], "parcel_batches": report.get("parcel_batches")}


def score(out, folder, seeds, jobs, runs_dir=None, described=True):
    import hashlib

    from joblib import Parallel, delayed

    import factor_map as F

    if not hashlib.sha256(S6.PARCELS.read_bytes()).hexdigest().startswith(S6.PARCELS_SHA):
        raise SystemExit("stage 151's parcels are not the file the rules fixed")
    step_a = json.loads(S6.STEP_A.read_text())
    ents = S6.entries(step_a)
    if len(ents) != 57:
        raise SystemExit(f"{len(ents)} entries, not stage 166's 57")
    z = F.factors("test")
    unique = np.load(S6.TARGETS)["unique"]
    paths = {(arm, s, k): export_path(folder, arm, s, k) for arm in ARMS for s in seeds for k in KINDS}
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        raise SystemExit(f"missing exports: {missing}")
    rows = Parallel(n_jobs=jobs, backend="loky")(
        delayed(S6.read_entry)(p, c, f, v, z, unique) for p in paths.values() for c, f in ents for v in S6.VIEWS)
    reads = {}
    for p, c, f, v, r in rows:
        reads.setdefault(p, {}).setdefault(S6.key(c, f), {})[v] = r
    with np.load(S6.PARCELS) as m:
        labels = m["geometric"]
    masks = {c: labels == int(c[1:]) for c in sorted({c for c, _ in ents})}
    feats = dict(Parallel(n_jobs=min(jobs, 2), backend="loky")(delayed(component_features)(v, masks) for v in S6.VIEWS))
    rows = Parallel(n_jobs=jobs, backend="loky")(
        delayed(S6.read_component)(feats[v][(c, cond)], c, f, v, cond, unique)
        for c, f in ents for v in S6.VIEWS for cond in ("unmoved", "moved", "matched"))
    comp = {"unmoved": {}, "moved": {}, "matched": {}}
    for c, f, v, cond, r in rows:
        comp[cond].setdefault(S6.key(c, f), {})[v] = r
    widths = dict(Parallel(n_jobs=jobs, backend="loky")(
        delayed(block_widths)(paths[(arm, s, k)], z) for arm in ARMS for s in seeds for k in ("trained", "at20000")))
    report = {"stage": "167", "part": "synthetic", "entries": [S6.key(c, f) for c, f in ents], "seeds": list(seeds),
              "arms": {}, "components": comp}
    for arm in ARMS:
        runs = {}
        for s in seeds:
            tr, at, fl, mv = (reads[str(paths[(arm, s, k)])] for k in KINDS)
            h, h20, hf = (S6.holds(x, step_a, ents) for x in (tr, at, fl))
            runs[str(s)] = {
                "reads": {"trained": tr, "at20000": at, "floor": fl, "moved": mv},
                "held": h, "held_n": int(sum(h.values())), "passes": S6.run_passes(h),
                "relaxed_passes": relaxed_passes(h),
                "held_20000": h20, "held_20000_n": int(sum(h20.values())), "passes_20000": S6.run_passes(h20),
                "floor_held_n": int(sum(hf.values())),
                "drop": S6.drop(tr, mv, ents),
                "width": widths[str(paths[(arm, s, "trained")])],
                "width_20000": widths[str(paths[(arm, s, "at20000")])],
            }
            if runs_dir:
                run = Path(runs_dir) / f"{RUN_PREFIX[arm]}_s{s}"
                if (run / "report.json").exists():
                    runs[str(s)]["curves"] = S6.curves(run)
                    runs[str(s)]["last"] = parcel_losses(run)
        report["arms"][arm] = runs
    Path(out).write_text(json.dumps(report, indent=1) + "\n")
    if described:
        rows = Parallel(n_jobs=jobs, backend="loky")(
            delayed(S6.described_one)(paths[(arm, s, "trained")], z, step_a) for arm in ARMS for s in seeds)
        by_path = dict(rows)
        for arm in ARMS:
            for s in seeds:
                report["arms"][arm][str(s)]["described"] = by_path[str(paths[(arm, s, "trained")])]
        Path(out).write_text(json.dumps(report, indent=1) + "\n")
    return report


def summarize(report):
    ents = [tuple(k.split("|")) for k in report["entries"]]
    out = {}
    for arm in ARMS:
        runs = report["arms"][arm]
        floor = float(np.median([r["floor_held_n"] / len(ents) for r in runs.values()]))
        verdict = verdict_runs(sum(r["passes"] for r in runs.values()), len(runs))
        if floor >= S6.FLOOR_LINE:
            verdict += " (marked: the floors hold at least half the entries, so no evidence of training)"
        out[arm] = {
            "passed": sum(r["passes"] for r in runs.values()), "runs": len(runs), "floor_fraction": floor,
            "verdict": verdict, "width": float(np.median([run_width(r["width"]) for r in runs.values()])),
            "width_20000": float(np.median([run_width(r["width_20000"]) for r in runs.values()])),
            "relaxed_passed": sum(r["relaxed_passes"] for r in runs.values()),
            "passed_20000": sum(r["passes_20000"] for r in runs.values()),
            "block_drop": float(np.median([r["drop"] for r in runs.values()])),
            "block_level": float(np.median([np.median([S6.lower(r["reads"]["trained"], S6.key(c, f)) for c, f in ents])
                                            for r in runs.values()])),
        }
    seeds = [s for s in report["arms"]["a"] if s in report["arms"]["b"]]
    diffs = [report["arms"]["b"][s]["held_n"] - report["arms"]["a"][s]["held_n"] for s in seeds]
    comp = report["components"]
    out["d167"] = {"diffs": diffs, "median": float(np.median(diffs)) if diffs else None, "verdict": verdict_d167(diffs)}
    out["w167"] = {"a": out["a"]["width"], "b": out["b"]["width"],
                   "verdict": verdict_w167(out["a"]["width"], out["b"]["width"], min(out["a"]["runs"], out["b"]["runs"]))}
    out["component_drop"] = S6.drop(comp["unmoved"], comp["moved"], ents)
    out["component_level"] = float(np.median([S6.lower(comp["unmoved"], S6.key(c, f)) for c, f in ents]))
    for arm in ARMS:
        out[arm]["t166"] = S6.verdict_t166(out["component_drop"], out[arm]["block_drop"], out["component_level"],
                                           out[arm]["block_level"])
    return out


def matched_share(reads, comp, ents):
    """Median over entries of the block's lower-view read over the 8-component baseline's (where it reads >= .10)."""
    shares = [S6.lower(reads, S6.key(c, f)) / S6.lower(comp["matched"], S6.key(c, f)) for c, f in ents
              if S6.lower(comp["matched"], S6.key(c, f)) >= 0.10]
    return float(np.median(shares)) if shares else None, len(shares)


def rules(path, summary_path=None, stage166_score=STAGE166 / "score.json"):
    report = json.loads(Path(path).read_text())
    step_a = json.loads(S6.STEP_A.read_text())
    sm = summarize(report)
    ents = report["entries"]
    pairs = [tuple(k.split("|")) for k in ents]
    comp = report["components"]
    ref = json.loads(Path(stage166_score).read_text()) if Path(stage166_score).exists() else None
    lines = [f"stage 167, synthetic: stage 166's {len(ents)} entries; held = block reads >= {S6.COVERAGE:.2f} of u in "
             f"both views; a run passes at >= {math.ceil(S6.RUN_HOLDS * len(ents))} held incl. every burden and "
             "ventricle entry"]
    for arm in ARMS:
        lines.append(f"-- arm {ARM_NAMES[arm]}, 40,000 steps: held (floor), must entries, verdict, shift drop, width")
        for s, r in report["arms"][arm].items():
            must = " ".join(f"{k}{'' if r['held'][k] else '!'}" for k in ents if k.split("|")[1] in S6.MUST)
            lines.append(f"  s{s}: held {r['held_n']}/{len(ents)} (floor {r['floor_held_n']}); must {must}; "
                         f"{'passes' if r['passes'] else 'fails'}; drop {r['drop']:+.3f}; width {run_width(r['width']):.2f}")
    lines.append("-- per entry: u (lower view) | components 64 unmoved / 8 unmoved | A's reads | B's reads (lower view)")
    for k in ents:
        c, f = k.split("|")
        u = min(step_a["regions"][c][v]["unique"][f] for v in S6.VIEWS)
        row = [" ".join(f"{S6.lower(r['reads']['trained'], k):.2f}{'' if r['held'][k] else '!'}"
                        for r in report["arms"][arm].values()) for arm in ARMS]
        lines.append(f"  {k:16s} u {u:.2f} | {S6.lower(comp['unmoved'], k):.2f} / {S6.lower(comp['matched'], k):.2f} | "
                     f"{row[0]} | {row[1]}")
    lines.append(f"rule L167 (A at 40,000): {sm['a']['passed']} of {sm['a']['runs']} runs pass; floors hold a median "
                 f"{sm['a']['floor_fraction']:.0%}: {sm['a']['verdict']}")
    lines.append(f"rule P167 (B at 40,000): {sm['b']['passed']} of {sm['b']['runs']} runs pass; floors hold a median "
                 f"{sm['b']['floor_fraction']:.0%}: {sm['b']['verdict']}")
    d = sm["d167"]
    lines.append(f"rule D167 (B - A held, by seed {', '.join(report['arms']['a'])}): "
                 f"{' '.join(f'{x:+d}' for x in d['diffs'])}; median {d['median']:+.1f}: {d['verdict']}")
    w = sm["w167"]
    lines.append(f"rule W167 (median block TwoNN width): A {w['a']:.2f}, B {w['b']:.2f}, B - A {w['b'] - w['a']:+.2f}: "
                 f"{w['verdict']}")
    lines.append("-- described")
    at = {arm: " ".join(str(r["held_20000_n"]) for r in report["arms"][arm].values()) for arm in ARMS}
    ref20 = " ".join(str(ref["runs"][s]["held_n"]) for s in report["arms"]["a"] if s in ref["runs"]) if ref else "?"
    lines.append(f"  held at 20,000 by seed: stage 166 {ref20}; A {at['a']}; B {at['b']} (runs passing: A "
                 f"{sm['a']['passed_20000']}, B {sm['b']['passed_20000']}); width at 20,000: A "
                 f"{sm['a']['width_20000']:.2f}, B {sm['b']['width_20000']:.2f}")
    lines.append(f"  without {RELAXED_DROP} as a must entry: A {sm['a']['relaxed_passed']} of {sm['a']['runs']} runs "
                 f"pass, B {sm['b']['relaxed_passed']} of {sm['b']['runs']}")
    for arm in ARMS:
        share = [matched_share(r["reads"]["trained"], comp, pairs) for r in report["arms"][arm].values()]
        lines.append(f"  matched width ({MATCHED} components): arm {arm.upper()} blocks read a median "
                     f"{np.median([x for x, _ in share]):.2f} of them ({share[0][1]} entries where they read >= .10)")
    if ref:
        share = [matched_share(r["reads"]["trained"], comp, pairs) for r in ref["runs"].values()]
        lines.append(f"  matched width: stage 166's blocks (20,000 steps) read a median {np.median([x for x, _ in share]):.2f}")
    lines.append(f"  T166's reading: components drop {sm['component_drop']:+.3f} (level {sm['component_level']:.2f}); "
                 f"A drops {sm['a']['block_drop']:+.3f} (level {sm['a']['block_level']:.2f}): {sm['a']['t166']}; "
                 f"B drops {sm['b']['block_drop']:+.3f} (level {sm['b']['block_level']:.2f}): {sm['b']['t166']}")
    for arm in ARMS:
        for s, r in report["arms"][arm].items():
            parts = []
            if "last" in r:
                lo = r["last"]["loss"]
                others = [v for k, v in lo.items() if k not in ("mean", "g09")]
                parts.append(f"loss {r['curves']['loss_first']:.2f} -> {lo['mean']:.2f}; g09 {lo['g09']:.2f} (others "
                             f"{min(others):.2f}-{max(others):.2f}); g09 cross-view r {r['last']['cross_view_r']['g09']:.2f}")
            dd = r.get("described")
            if dd:
                pur = [x["purity"] for v in S6.VIEWS for x in dd["purity"][v].values() if x["purity"] is not None]
                parts.append(f"purity median {np.median(pur):.2f} ({sum(p >= S6.PURITY for p in pur)}/{len(pur)} "
                             f">= {S6.PURITY:.2f}); whole code holds (kernel) {dd['holds_kernel']}")
            if parts:
                lines.append(f"  {arm.upper()} s{s}: " + "; ".join(parts))
    text = "\n".join(lines)
    print(text)
    if summary_path:
        Path(summary_path).write_text(text + "\n")
    return sm


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("out", type=Path)
    s.add_argument("folder", type=Path)
    s.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    s.add_argument("--jobs", type=int, default=6)
    s.add_argument("--runs", type=Path, default=S6.D / "runs")
    s.add_argument("--no-described", action="store_true")
    r = sub.add_parser("rules")
    r.add_argument("out", type=Path)
    r.add_argument("--summary", type=Path)
    a = p.parse_args(argv)
    if a.cmd == "score":
        score(a.out, a.folder, a.seeds, a.jobs, a.runs, not a.no_described)
    else:
        rules(a.out, a.summary)


if __name__ == "__main__":
    sys.exit(main())

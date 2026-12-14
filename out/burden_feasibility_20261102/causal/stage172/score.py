"""Stage 172's synthetic reading: rules R172, L172, G172 and D172 (HANDOFF section 6, written 10 Dec 05:51, before any
of this code and before any run), and the described measures. Labels only score.

Everything stage 166 defined is reused from its score.py, and stage 167's helpers from its score.py, both loaded from
their files and unchanged: the 57 entries, the readout (stage 145's C1: kernel R2 of the factor's unique part from the
parcel's block), held (>= .70 of u in both views), a run passing (>= 52 of 57 held, including every burden and
ventricle entry), the shift drop, T166's verdict, the widths, the pass without g09|burden as a must entry and the
matched-width share. The component baselines are stage 167's score.json's: they depend only on the bank and the
parcels.

Arms, seeds 166-170: B80 (stage 167's arm B, --parcel-batches, 80,000 steps) and D80 (the same with stage 169's
--readout dense). Exports per run, in EXPORT_DIR as {arm}_s{seed}_{kind}.npz: trained (step 80,000), at40000 (the kept
step-40,000 model), untrained (the floor) and shifttag2 (trained, test subjects moved by stage 165's tag-2 shifts).

  R172 (B80 at 80,000; per seed, the sulcal and lr entries held, of 15 each): sulcal >= 12 and lr >= 13 in >= 4 of 5
        seeds: the trade was a race, B holds both; sulcal <= 5 in >= 4 of 5 seeds: sulcal stalls in B; otherwise
        unresolved.
  L172 (each arm at 80,000): 4 or 5 of 5 runs pass: yes; 2 or fewer: no; 3: unresolved; marked when the floors hold
        >= 50% of the entries.
  G172 (D80 at 80,000): g09|burden held in >= 4 of 5 runs: the dense readout gives g09 its burden; in <= 1: it does
        not; otherwise unresolved.
  D172 (held entries, D80 minus B80 at 80,000, paired by seed): above in >= 4 seeds and median >= +5: the dense
        readout adds; below in >= 4 seeds and median <= -5: it costs; |median| <= 2: no difference; otherwise
        unresolved.

    python score.py score OUT_JSON EXPORT_DIR [--seeds 166 ... 170] [--jobs 6] [--runs DIR] [--no-described]
                                              [--components STAGE167_SCORE_JSON]
    python score.py rules OUT_JSON [--summary TXT] [--stage167 STAGE167_SCORE_JSON]
"""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STAGE167 = HERE.parent / "stage167"
_spec = importlib.util.spec_from_file_location("score167", STAGE167 / "score.py")
S7 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S7)  # loads stage 166's score.py as S7.S6, which puts stages 137, 96, 145 and 165 on sys.path
S6 = S7.S6

SEEDS = (166, 167, 168, 169, 170)
ARMS = ("b80", "d80")
ARM_NAMES = {"b80": "B80, parcel batches", "d80": "D80, parcel batches + dense readout"}
KINDS = ("trained", "at40000", "untrained", "shifttag2")
RUN_PREFIX = {
    "b80": "ssl_geo16pb_restail_t104_causal_nofield_fixedpos_codebatch_c8x16_80k_a100",
    "d80": "ssl_geo16pb_resdense_t104_causal_nofield_fixedpos_codebatch_c8x16_80k_a100",
}
R_SULCAL, R_LR, R_STALL, R_SEEDS = 12, 13, 5, 4
G_YES, G_NO = 4, 1
D_ADD, D_SAME = 5, 2
G09_BURDEN = "g09|burden"
FACTORS = ("brain", "thickness", "temporal", "lr", "sulcal", "ventricle", "burden")
RECORD_STEPS = (20000, 40000, 60000, 80000)


def export_path(folder, arm, seed, kind):
    return Path(folder) / f"{arm}_s{seed}_{kind}.npz"


def factor_held(held, factor):
    return int(sum(v for k, v in held.items() if k.split("|")[1] == factor))


def verdict_r172(counts):
    """counts: per seed, (sulcal entries held, lr entries held) for B80 at 80,000."""
    if len(counts) != 5:
        return "not read (the rule needs 5 runs)"
    if sum(s >= R_SULCAL and lr >= R_LR for s, lr in counts) >= R_SEEDS:
        return "the trade was a race: B holds both"
    if sum(s <= R_STALL for s, _ in counts) >= R_SEEDS:
        return "sulcal stalls in B"
    return "unresolved"


def verdict_runs(passed, runs):
    """L172: stage 166's thresholds on the number of passing runs."""
    return S7.verdict_runs(passed, runs)


def verdict_g172(held_runs, runs):
    if runs != 5:
        return "not read (the rule needs 5 runs)"
    if held_runs >= G_YES:
        return "the dense readout gives g09 its burden"
    if held_runs <= G_NO:
        return "it does not"
    return "unresolved"


def verdict_d172(diffs):
    """diffs: D80 minus B80 held entries per seed (5 pairs)."""
    if len(diffs) != 5:
        return "not read (the rule needs 5 pairs)"
    med = float(np.median(diffs))
    if sum(d > 0 for d in diffs) >= 4 and med >= D_ADD:
        return "the dense readout adds"
    if sum(d < 0 for d in diffs) >= 4 and med <= -D_ADD:
        return "the dense readout costs"
    if abs(med) <= D_SAME:
        return "no difference"
    return "unresolved"


def share(reads, step_a, k):
    """An entry's read as a share of u: the lower over views of read / u (held is a share >= .70)."""
    c, f = k.split("|")
    return min(reads[k][v] / step_a["regions"][c][v]["unique"][f] for v in S6.VIEWS)


def factor_shares(reads, step_a, ents):
    """Per factor, the median share of u over its entries."""
    return {f: float(np.median([share(reads, step_a, k) for k in ents if k.split("|")[1] == f]))
            for f in FACTORS if any(k.split("|")[1] == f for k in ents)}


def record_reads(run, ents):
    """The training record's reads (ridge R2 of the full factor, lower view) at RECORD_STEPS: per factor, the median over
    the parcels where the factor is an entry; described only."""
    hist = {h["step"]: h for h in json.loads((Path(run) / "report.json").read_text())["history"]}
    out = {}
    for f in FACTORS:
        parcels = [k.split("|")[0] for k in ents if k.split("|")[1] == f]
        out[f] = {str(s): float(np.median([min(hist[s]["test"]["t1"][c][f], hist[s]["test"]["flair"][c][f])
                                           for c in parcels])) for s in RECORD_STEPS if s in hist and parcels}
    return out


def load_components(path, ents):
    comp = json.loads(Path(path).read_text())["components"]
    keys = [S6.key(c, f) for c, f in ents]
    for cond in ("unmoved", "moved", "matched"):
        lost = [k for k in keys if k not in comp[cond]]
        if lost:
            raise SystemExit(f"{path}: components[{cond}] lacks {lost}")
    return comp


def score(out, folder, seeds, jobs, runs_dir=None, described=True, components=STAGE167 / "score.json"):
    import hashlib

    from joblib import Parallel, delayed

    import factor_map as F

    if not hashlib.sha256(S6.PARCELS.read_bytes()).hexdigest().startswith(S6.PARCELS_SHA):
        raise SystemExit("stage 151's parcels are not the file the rules fixed")
    step_a = json.loads(S6.STEP_A.read_text())
    ents = S6.entries(step_a)
    if len(ents) != 57:
        raise SystemExit(f"{len(ents)} entries, not stage 166's 57")
    comp = load_components(components, ents)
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
    widths = dict(Parallel(n_jobs=jobs, backend="loky")(
        delayed(S7.block_widths)(paths[(arm, s, k)], z) for arm in ARMS for s in seeds for k in ("trained", "at40000")))
    keys = [S6.key(c, f) for c, f in ents]
    report = {"stage": "172", "part": "synthetic", "entries": keys, "seeds": list(seeds), "arms": {},
              "components": comp, "components_from": str(components)}
    for arm in ARMS:
        runs = {}
        for s in seeds:
            tr, at, fl, mv = (reads[str(paths[(arm, s, k)])] for k in KINDS)
            h, h40, hf = (S6.holds(x, step_a, ents) for x in (tr, at, fl))
            runs[str(s)] = {
                "reads": {"trained": tr, "at40000": at, "floor": fl, "moved": mv},
                "held": h, "held_n": int(sum(h.values())), "passes": S6.run_passes(h),
                "relaxed_passes": S7.relaxed_passes(h),
                "held_40000": h40, "held_40000_n": int(sum(h40.values())), "passes_40000": S6.run_passes(h40),
                "floor_held_n": int(sum(hf.values())),
                "drop": S6.drop(tr, mv, ents),
                "width": widths[str(paths[(arm, s, "trained")])],
                "width_40000": widths[str(paths[(arm, s, "at40000")])],
                "shares": factor_shares(tr, step_a, keys), "shares_40000": factor_shares(at, step_a, keys),
            }
            if runs_dir:
                run = Path(runs_dir) / f"{RUN_PREFIX[arm]}_s{s}"
                if (run / "report.json").exists():
                    runs[str(s)]["curves"] = S6.curves(run)
                    runs[str(s)]["last"] = S7.parcel_losses(run)
                    runs[str(s)]["record"] = record_reads(run, keys)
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
            "verdict": verdict, "width": float(np.median([S7.run_width(r["width"]) for r in runs.values()])),
            "width_40000": float(np.median([S7.run_width(r["width_40000"]) for r in runs.values()])),
            "relaxed_passed": sum(r["relaxed_passes"] for r in runs.values()),
            "passed_40000": sum(r["passes_40000"] for r in runs.values()),
            "block_drop": float(np.median([r["drop"] for r in runs.values()])),
            "block_level": float(np.median([np.median([S6.lower(r["reads"]["trained"], S6.key(c, f)) for c, f in ents])
                                            for r in runs.values()])),
            "factors": {f: [factor_held(r["held"], f) for r in runs.values()] for f in FACTORS},
            "factors_40000": {f: [factor_held(r["held_40000"], f) for r in runs.values()] for f in FACTORS},
        }
    b = report["arms"]["b80"]
    counts = [(factor_held(r["held"], "sulcal"), factor_held(r["held"], "lr")) for r in b.values()]
    out["r172"] = {"counts": counts, "verdict": verdict_r172(counts)}
    d = report["arms"]["d80"]
    g = [bool(r["held"][G09_BURDEN]) for r in d.values()]
    out["g172"] = {"held": g, "verdict": verdict_g172(sum(g), len(g))}
    seeds = [s for s in b if s in d]
    diffs = [d[s]["held_n"] - b[s]["held_n"] for s in seeds]
    out["d172"] = {"diffs": diffs, "median": float(np.median(diffs)) if diffs else None, "verdict": verdict_d172(diffs)}
    comp = report["components"]
    out["component_drop"] = S6.drop(comp["unmoved"], comp["moved"], ents)
    out["component_level"] = float(np.median([S6.lower(comp["unmoved"], S6.key(c, f)) for c, f in ents]))
    for arm in ARMS:
        out[arm]["t166"] = S6.verdict_t166(out["component_drop"], out[arm]["block_drop"], out["component_level"],
                                           out[arm]["block_level"])
    return out


def rules(path, summary_path=None, stage167_score=STAGE167 / "score.json"):
    report = json.loads(Path(path).read_text())
    step_a = json.loads(S6.STEP_A.read_text())
    sm = summarize(report)
    ents = report["entries"]
    pairs = [tuple(k.split("|")) for k in ents]
    comp = report["components"]
    ref = json.loads(Path(stage167_score).read_text()) if Path(stage167_score).exists() else None
    lines = [f"stage 172, synthetic: stage 166's {len(ents)} entries; held = block reads >= {S6.COVERAGE:.2f} of u in "
             f"both views; a run passes at >= {int(np.ceil(S6.RUN_HOLDS * len(ents)))} held incl. every burden and "
             "ventricle entry"]
    for arm in ARMS:
        lines.append(f"-- arm {ARM_NAMES[arm]}, 80,000 steps: held (floor), must entries, verdict, shift drop, width")
        for s, r in report["arms"][arm].items():
            must = " ".join(f"{k}{'' if r['held'][k] else '!'}" for k in ents if k.split("|")[1] in S6.MUST)
            lines.append(f"  s{s}: held {r['held_n']}/{len(ents)} (floor {r['floor_held_n']}); must {must}; "
                         f"{'passes' if r['passes'] else 'fails'}; drop {r['drop']:+.3f}; "
                         f"width {S7.run_width(r['width']):.2f}")
    lines.append("-- per entry: u (lower view) | components 64 unmoved / 8 unmoved | B80's reads | D80's reads "
                 "(lower view, 80,000)")
    for k in ents:
        c, f = k.split("|")
        u = min(step_a["regions"][c][v]["unique"][f] for v in S6.VIEWS)
        row = [" ".join(f"{S6.lower(r['reads']['trained'], k):.2f}{'' if r['held'][k] else '!'}"
                        for r in report["arms"][arm].values()) for arm in ARMS]
        lines.append(f"  {k:16s} u {u:.2f} | {S6.lower(comp['unmoved'], k):.2f} / {S6.lower(comp['matched'], k):.2f} | "
                     f"{row[0]} | {row[1]}")
    r = sm["r172"]
    lines.append(f"rule R172 (B80 at 80,000; sulcal / lr entries held of 15, by seed "
                 f"{', '.join(report['arms']['b80'])}): {' '.join(f'{s}/{lr}' for s, lr in r['counts'])}: "
                 f"{r['verdict']}")
    for arm, name in (("b80", "B80"), ("d80", "D80")):
        lines.append(f"rule L172 ({name} at 80,000): {sm[arm]['passed']} of {sm[arm]['runs']} runs pass; floors hold a "
                     f"median {sm[arm]['floor_fraction']:.0%}: {sm[arm]['verdict']}")
    g = sm["g172"]
    lines.append(f"rule G172 (D80, {G09_BURDEN} held by seed): {' '.join('yes' if x else 'no' for x in g['held'])}: "
                 f"{g['verdict']}")
    d = sm["d172"]
    lines.append(f"rule D172 (D80 - B80 held, by seed): {' '.join(f'{x:+d}' for x in d['diffs'])}; median "
                 f"{d['median']:+.1f}: {d['verdict']}")
    lines.append("-- described")
    for arm in ARMS:
        a = sm[arm]
        per = "; ".join(f"{f} {'/'.join(map(str, a['factors_40000'][f]))} -> {'/'.join(map(str, a['factors'][f]))}"
                        for f in FACTORS)
        lines.append(f"  {arm.upper()} entries held per factor by seed, 40,000 -> 80,000: {per}")
    for arm in ARMS:
        runs = report["arms"][arm].values()
        sh = "; ".join(f"{f} {np.median([x['shares_40000'][f] for x in runs]):.2f} -> "
                       f"{np.median([x['shares'][f] for x in runs]):.2f}" for f in FACTORS)
        g09 = " ".join(f"{share(x['reads']['trained'], step_a, G09_BURDEN):.2f}" for x in runs)
        lines.append(f"  {arm.upper()} share of u, median over a factor's entries then seeds, 40,000 -> 80,000: {sh}; "
                     f"{G09_BURDEN} by seed at 80,000: {g09}")
    if ref:
        b40 = " ".join(str(ref["arms"]["b"][s]["held_n"]) for s in report["arms"]["b80"] if s in ref["arms"]["b"])
    else:
        b40 = "?"
    at = {arm: " ".join(str(x["held_40000_n"]) for x in report["arms"][arm].values()) for arm in ARMS}
    lines.append(f"  held at 40,000 by seed: stage 167's B {b40}; B80 {at['b80']}; D80 {at['d80']} (runs passing: B80 "
                 f"{sm['b80']['passed_40000']}, D80 {sm['d80']['passed_40000']}); width at 40,000: B80 "
                 f"{sm['b80']['width_40000']:.2f}, D80 {sm['d80']['width_40000']:.2f}")
    lines.append(f"  without {S7.RELAXED_DROP} as a must entry: B80 {sm['b80']['relaxed_passed']} of {sm['b80']['runs']} "
                 f"runs pass, D80 {sm['d80']['relaxed_passed']} of {sm['d80']['runs']}")
    for arm in ARMS:
        recs = [x["record"] for x in report["arms"][arm].values() if "record" in x]
        if recs:
            txt = "; ".join(f + " " + " ".join(f"{np.median([rc[f][s] for rc in recs if s in rc[f]]):.2f}"
                                               for s in map(str, RECORD_STEPS) if any(s in rc[f] for rc in recs))
                            for f in ("lr", "sulcal", "burden"))
            lines.append(f"  {arm.upper()} training record (ridge R2, full factor, lower view; steps "
                         f"{', '.join(f'{s // 1000}k' for s in RECORD_STEPS)}): {txt}")
    for arm in ARMS:
        shares = [S7.matched_share(x["reads"]["trained"], comp, pairs) for x in report["arms"][arm].values()]
        lines.append(f"  matched width ({S7.MATCHED} components): {arm.upper()} blocks read a median "
                     f"{np.median([v for v, _ in shares]):.2f} of them ({shares[0][1]} entries where they read >= .10)")
    lines.append(f"  T166's reading: components drop {sm['component_drop']:+.3f} (level {sm['component_level']:.2f}); "
                 f"B80 drops {sm['b80']['block_drop']:+.3f} (level {sm['b80']['block_level']:.2f}): {sm['b80']['t166']}; "
                 f"D80 drops {sm['d80']['block_drop']:+.3f} (level {sm['d80']['block_level']:.2f}): {sm['d80']['t166']}")
    for arm in ARMS:
        for s, x in report["arms"][arm].items():
            parts = []
            if "last" in x:
                lo = x["last"]["loss"]
                others = [v for k, v in lo.items() if k not in ("mean", "g09")]
                parts.append(f"loss {x['curves']['loss_first']:.2f} -> {lo['mean']:.2f}; g09 {lo['g09']:.2f} (others "
                             f"{min(others):.2f}-{max(others):.2f}); g09 cross-view r {x['last']['cross_view_r']['g09']:.2f}")
            dd = x.get("described")
            if dd:
                pur = [p["purity"] for v in S6.VIEWS for p in dd["purity"][v].values() if p["purity"] is not None]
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
    s.add_argument("--components", type=Path, default=STAGE167 / "score.json")
    r = sub.add_parser("rules")
    r.add_argument("out", type=Path)
    r.add_argument("--summary", type=Path)
    r.add_argument("--stage167", type=Path, default=STAGE167 / "score.json")
    a = p.parse_args(argv)
    if a.cmd == "score":
        score(a.out, a.folder, a.seeds, a.jobs, a.runs, not a.no_described, a.components)
    else:
        rules(a.out, a.summary, a.stage167)


if __name__ == "__main__":
    sys.exit(main())

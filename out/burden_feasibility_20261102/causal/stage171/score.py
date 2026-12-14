"""Stage 171's synthetic reading: rules U171 and D171 (causal/stage171/NOTES.md: written 9 Dec 23:06, amended 10 Dec
05:51 and 12:34, before any of this code and before any run), and the described measures. Labels only score.

Everything stage 166 defined is reused from its score.py, and stages 167's and 172's helpers from theirs, all loaded
from their files and unchanged: the 57 entries, the readout (stage 145's C1: kernel R2 of the factor's unique part
from the parcel's block), held (>= .70 of u in both views), a run passing (>= 52 of 57 held, including every burden
and ventricle entry), the shift drop, T166's verdict, the widths, the share of u and the training record's reads.
The component baselines are stage 167's score.json's: they depend only on the bank and the parcels.

Arms, seeds 166-170, both read at 40,000 steps:
  untied  B80's settings with --untied (stage 171's runs). Exports in EXPORT_DIR as untied_s{seed}_{kind}.npz: trained
          (40,000), at20000 (the kept step-20,000 model), untrained, shifttag2 (trained, test subjects moved by stage
          165's tag-2 shifts).
  ref     B80 at 40,000 (stage 172's runs). Exports in REF_DIR (stage 172's) as b80_s{seed}_{kind}.npz: at40000 (the
          reference) and untrained (the floor, the reference's, which the untied arm shares: one start).

  U171 (untied at 40,000): 4 or 5 of 5 runs pass: untied backbones give each parcel's content as a block; 2 or fewer:
        they do not; 3: unresolved; marked when the floors hold >= 50% of the entries.
  D171 (held entries, untied minus B80 at 40,000, paired by seed; D169's thresholds): above in >= 4 seeds and median
        >= +5: untying adds; below in >= 4 seeds and median <= -5: it costs; |median| <= 2: no difference; otherwise
        unresolved.

    python score.py score OUT_JSON EXPORT_DIR [--ref-dir STAGE172_EXPORTS] [--seeds 166 ... 170] [--jobs 6]
                                              [--untied-runs PATTERN] [--ref-runs PATTERN] [--keep-step 20000]
    python score.py rules OUT_JSON [--summary TXT]
(PATTERN: a run folder with {seed} in it; by default the runs/ folder's stage 171 and B80 runs.)
"""

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STAGE172 = HERE.parent / "stage172"
_spec = importlib.util.spec_from_file_location("score172", STAGE172 / "score.py")
S2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S2)  # loads stage 167's score.py as S2.S7 and stage 166's as S2.S6
S7, S6 = S2.S7, S2.S6

SEEDS = (166, 167, 168, 169, 170)
KINDS = ("trained", "at20000", "untrained", "shifttag2")
REF_KINDS = ("at40000", "untrained")
UNTIED_PREFIX = "ssl_geo16pb_untied_restail_t104_causal_nofield_fixedpos_codebatch_c8x16_40k_a100"
REF_PREFIX = S2.RUN_PREFIX["b80"]
U_YES, U_NO = S6.PASS_RUNS, S6.FAIL_RUNS
D_ADD, D_SAME = 5, 2
FACTORS = S2.FACTORS
G09_BURDEN = S2.G09_BURDEN
SERIES = ("lr", "sulcal", "burden")
JOINT = ("lr", "brain")


def untied_path(folder, seed, kind):
    return Path(folder) / f"untied_s{seed}_{kind}.npz"


def ref_path(folder, seed, kind):
    return Path(folder) / f"b80_s{seed}_{kind}.npz"


def verdict_u171(passed, runs):
    if runs != 5:
        return "not read (the rule needs 5 runs)"
    if passed >= U_YES:
        return "untied backbones give each parcel's content as a block"
    if passed <= U_NO:
        return "they do not"
    return "unresolved"


def verdict_d171(diffs):
    """diffs: untied minus B80 held entries at 40,000, per seed (5 pairs)."""
    if len(diffs) != 5:
        return "not read (the rule needs 5 pairs)"
    med = float(np.median(diffs))
    if sum(d > 0 for d in diffs) >= 4 and med >= D_ADD:
        return "untying adds"
    if sum(d < 0 for d in diffs) >= 4 and med <= -D_ADD:
        return "untying costs"
    if abs(med) <= D_SAME:
        return "no difference"
    return "unresolved"


def per_parcel(held):
    """Entries held per parcel, of the parcel's entries."""
    out = {}
    for k, v in held.items():
        c = k.split("|")[0]
        n, m = out.get(c, (0, 0))
        out[c] = (n + int(v), m + 1)
    return {c: list(x) for c, x in sorted(out.items())}


def record_series(run, ents, upto=40000):
    """The training record every 2,000 steps up to ``upto``: per factor in SERIES, the median over the parcels where it
    is an entry of the lower view's ridge R2 of the full factor, and g09's burden read; described only."""
    hist = json.loads((Path(run) / "report.json").read_text())["history"]
    out = {f: {} for f in SERIES}
    out["g09_burden"] = {}
    for h in hist:
        s = h["step"]
        if s > upto or "test" not in h or "t1" not in h["test"]:
            continue
        t = h["test"]
        for f in SERIES:
            parcels = [k.split("|")[0] for k in ents if k.split("|")[1] == f]
            out[f][str(s)] = float(np.median([min(t["t1"][c][f], t["flair"][c][f]) for c in parcels]))
        out["g09_burden"][str(s)] = float(min(t["t1"]["g09"]["burden"], t["flair"]["g09"]["burden"]))
    return out


def joint_read(path, f, view, z, unique, ents):
    """Stage 168's E5: the factor's unique part from all its entry parcels' blocks together (stage 145's C1 readout)."""
    meta, codes = S6.load_blocks(path, z)
    group = sorted({c for c, g in ents if g == f})
    cols = np.concatenate([np.arange(*meta["blocks"][b]) for b in group])
    return str(path), f, view, S6.G.kernel_r2(codes[view][:, cols], unique[:, S6.G.NAMES.index(f)])


def losses_at(run, step):
    """A record's per-parcel loss (the mean over the 50 steps before it) and cross-view r, from the run's report.json."""
    for h in json.loads((Path(run) / "report.json").read_text())["history"]:
        if h["step"] == step:
            return {"step": step, "loss": {k: float(v) for k, v in h["loss"].items()},
                    "cross_view_r": h["test"]["cross_view_r"]}
    return None


def backbone_moves(run, parcels=S6.PARCELS, checkpoints=("model_20000.pt", "model.pt")):
    """Per parcel, how far its backbones moved from the shared start: ||theta_c - theta_0|| / ||theta_0|| over the
    backbone parameters, theta_0 rebuilt by stage 171's own build() at the run's seed (as its export rebuilds it)."""
    import torch

    spec = importlib.util.spec_from_file_location("parcel_warm171", HERE / "parcel_warm.py")
    PW = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(PW)
    warm = PW.C.load_warm()
    report = json.loads((Path(run) / "report.json").read_text())
    r = report["args"]
    a = argparse.Namespace(bank=r["bank"], parcels=str(parcels), key=r["key"], jitter=float(r["jitter"]),
                           rotate=float(r["rotate"]))
    names, masks, margin = PW.setup(a)
    if names != report["parcels"] or PW.masks_sha256(a.parcels) != report["masks_sha256"]:
        raise SystemExit(f"{run}: the parcels differ from the run's")
    _, init, _, _ = PW.build(warm, int(r["seed"]), int(report["units"]), r["t1key"], a.bank, "cpu", names, masks,
                             margin, False)
    p0 = {k: v.detach().double() for k, v in init.named_parameters()}
    n0 = math.sqrt(sum(float((v ** 2).sum()) for v in p0.values()))
    out = {}
    for ckpt in checkpoints:
        state = torch.load(Path(run) / ckpt, map_location="cpu")
        sd = state["model"]
        out[str(state["step"])] = {
            c: math.sqrt(sum(float(((sd[f"nets.{c}.{k}"].double() - v) ** 2).sum()) for k, v in p0.items())) / n0
            for c in names}
    return out


def score(out, folder, ref_dir, seeds, jobs, untied_runs, ref_runs, keep_step=20000,
          components=S2.STAGE167 / "score.json"):
    import hashlib

    from joblib import Parallel, delayed

    import factor_map as F

    if not hashlib.sha256(S6.PARCELS.read_bytes()).hexdigest().startswith(S6.PARCELS_SHA):
        raise SystemExit("stage 151's parcels are not the file the rules fixed")
    step_a = json.loads(S6.STEP_A.read_text())
    ents = S6.entries(step_a)
    if len(ents) != 57:
        raise SystemExit(f"{len(ents)} entries, not stage 166's 57")
    comp = S2.load_components(components, ents)
    z = F.factors("test")
    unique = np.load(S6.TARGETS)["unique"]
    paths = {("untied", s, k): untied_path(folder, s, k) for s in seeds for k in KINDS}
    paths.update({("ref", s, k): ref_path(ref_dir, s, k) for s in seeds for k in REF_KINDS})
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        raise SystemExit(f"missing exports: {missing}")
    rows = Parallel(n_jobs=jobs, backend="loky")(
        delayed(S6.read_entry)(p, c, f, v, z, unique) for p in paths.values() for c, f in ents for v in S6.VIEWS)
    reads = {}
    for p, c, f, v, r in rows:
        reads.setdefault(p, {}).setdefault(S6.key(c, f), {})[v] = r
    wkeys = [("untied", s, k) for s in seeds for k in ("trained", "at20000")] + [("ref", s, "at40000") for s in seeds]
    widths = dict(Parallel(n_jobs=jobs, backend="loky")(delayed(S7.block_widths)(paths[w], z) for w in wkeys))
    jkeys = [("untied", s, "trained") for s in seeds] + [("ref", s, "at40000") for s in seeds]
    jrows = Parallel(n_jobs=jobs, backend="loky")(
        delayed(joint_read)(paths[j], f, v, z, unique, ents) for j in jkeys for f in JOINT for v in S6.VIEWS)
    joint = {}
    for p, f, v, r in jrows:
        joint.setdefault(p, {}).setdefault(f, {})[v] = r
    keys = [S6.key(c, f) for c, f in ents]
    report = {"stage": "171", "part": "synthetic", "entries": keys, "seeds": list(seeds), "arms": {"untied": {}, "ref": {}},
              "components": comp, "components_from": str(components)}
    for s in seeds:
        tr, at, fl, mv = (reads[str(paths[("untied", s, k)])] for k in KINDS)
        rr, rf = (reads[str(paths[("ref", s, k)])] for k in REF_KINDS)
        h, h20, hf_own, hr, hf = (S6.holds(x, step_a, ents) for x in (tr, at, fl, rr, rf))
        floor_gap = max(abs(fl[k][v] - rf[k][v]) for k in keys for v in S6.VIEWS)
        u = {
            "reads": {"trained": tr, "at20000": at, "floor": fl, "moved": mv},
            "held": h, "held_n": int(sum(h.values())), "passes": S6.run_passes(h),
            "relaxed_passes": S7.relaxed_passes(h),
            "held_20000": h20, "held_20000_n": int(sum(h20.values())), "passes_20000": S6.run_passes(h20),
            "floor_held_n": int(sum(hf.values())), "own_floor_held_n": int(sum(hf_own.values())),
            "floor_max_gap": float(floor_gap),
            "drop": S6.drop(tr, mv, ents),
            "width": widths[str(paths[("untied", s, "trained")])],
            "width_20000": widths[str(paths[("untied", s, "at20000")])],
            "shares": S2.factor_shares(tr, step_a, keys), "per_parcel": per_parcel(h),
            "joint": joint[str(paths[("untied", s, "trained")])],
        }
        ref = {
            "reads": {"at40000": rr, "floor": rf},
            "held": hr, "held_n": int(sum(hr.values())), "passes": S6.run_passes(hr),
            "floor_held_n": int(sum(hf.values())),
            "width": widths[str(paths[("ref", s, "at40000")])],
            "shares": S2.factor_shares(rr, step_a, keys), "per_parcel": per_parcel(hr),
            "joint": joint[str(paths[("ref", s, "at40000")])],
        }
        urun = Path(untied_runs.format(seed=s))
        if (urun / "report.json").exists():
            u["curves"] = S6.curves(urun)
            u["last"] = S7.parcel_losses(urun)
            u["record"] = record_series(urun, keys)
            u["moves"] = backbone_moves(urun, checkpoints=(f"model_{keep_step}.pt", "model.pt"))
        rrun = Path(ref_runs.format(seed=s))
        if (rrun / "report.json").exists():
            ref["last"] = losses_at(rrun, 40000)
            ref["record"] = record_series(rrun, keys)
        report["arms"]["untied"][str(s)] = u
        report["arms"]["ref"][str(s)] = ref
    Path(out).write_text(json.dumps(report, indent=1) + "\n")
    return report


def summarize(report):
    ents = [tuple(k.split("|")) for k in report["entries"]]
    u, ref = report["arms"]["untied"], report["arms"]["ref"]
    floor = float(np.median([r["floor_held_n"] / len(ents) for r in u.values()]))
    passed = sum(r["passes"] for r in u.values())
    verdict = verdict_u171(passed, len(u))
    if floor >= S6.FLOOR_LINE:
        verdict += " (marked: the floors hold at least half the entries, so no evidence of training)"
    seeds = [s for s in u if s in ref]
    diffs = [u[s]["held_n"] - ref[s]["held_n"] for s in seeds]
    out = {
        "u171": {"passed": passed, "runs": len(u), "floor_fraction": floor, "verdict": verdict},
        "d171": {"diffs": diffs, "median": float(np.median(diffs)) if diffs else None, "verdict": verdict_d171(diffs)},
        "factors": {arm: {f: [S2.factor_held(r["held"], f) for r in runs.values()] for f in FACTORS}
                    for arm, runs in (("untied", u), ("ref", ref))},
        "factors_20000": {f: [S2.factor_held(r["held_20000"], f) for r in u.values()] for f in FACTORS},
        "ref_passed": sum(r["passes"] for r in ref.values()),
        "width": {"untied": float(np.median([S7.run_width(r["width"]) for r in u.values()])),
                  "untied_20000": float(np.median([S7.run_width(r["width_20000"]) for r in u.values()])),
                  "ref": float(np.median([S7.run_width(r["width"]) for r in ref.values()]))},
        "block_drop": float(np.median([r["drop"] for r in u.values()])),
        "block_level": float(np.median([np.median([S6.lower(r["reads"]["trained"], S6.key(c, f)) for c, f in ents])
                                        for r in u.values()])),
    }
    comp = report["components"]
    out["component_drop"] = S6.drop(comp["unmoved"], comp["moved"], ents)
    out["component_level"] = float(np.median([S6.lower(comp["unmoved"], S6.key(c, f)) for c, f in ents]))
    out["t166"] = S6.verdict_t166(out["component_drop"], out["block_drop"], out["component_level"], out["block_level"])
    return out


def rules(path, summary_path=None, stage167_score=S2.STAGE167 / "score.json"):
    report = json.loads(Path(path).read_text())
    step_a = json.loads(S6.STEP_A.read_text())
    sm = summarize(report)
    ents = report["entries"]
    pairs = [tuple(k.split("|")) for k in ents]
    comp = report["components"]
    u, ref = report["arms"]["untied"], report["arms"]["ref"]
    old = json.loads(Path(stage167_score).read_text())["arms"]["b"] if Path(stage167_score).exists() else {}
    lines = [f"stage 171, synthetic: stage 166's {len(ents)} entries; held = block reads >= {S6.COVERAGE:.2f} of u in "
             f"both views; a run passes at >= {int(np.ceil(S6.RUN_HOLDS * len(ents)))} held incl. every burden and "
             "ventricle entry; both arms at 40,000 steps"]
    lines.append("-- untied (B80's settings + --untied) against B80 at 40,000: held (floor), must entries, verdict, "
                 "shift drop, width")
    for s, r in u.items():
        must = " ".join(f"{k}{'' if r['held'][k] else '!'}" for k in ents if k.split("|")[1] in S6.MUST)
        rmust = " ".join(f"{k}{'' if ref[s]['held'][k] else '!'}" for k in ents if k.split("|")[1] in S6.MUST)
        lines.append(f"  s{s}: untied held {r['held_n']}/{len(ents)} (floor {r['floor_held_n']}); must {must}; "
                     f"{'passes' if r['passes'] else 'fails'}; drop {r['drop']:+.3f}; width "
                     f"{S7.run_width(r['width']):.2f} | B80 held {ref[s]['held_n']}; must {rmust}; "
                     f"{'passes' if ref[s]['passes'] else 'fails'}; width {S7.run_width(ref[s]['width']):.2f}")
    lines.append("-- per entry: u (lower view) | components 64 unmoved / 8 unmoved | untied's reads | B80's reads "
                 "(lower view, 40,000)")
    for k in ents:
        c, f = k.split("|")
        uu = min(step_a["regions"][c][v]["unique"][f] for v in S6.VIEWS)
        row = [" ".join(f"{S6.lower(r['reads'][kind], k):.2f}{'' if r['held'][k] else '!'}" for r in runs.values())
               for runs, kind in ((u, "trained"), (ref, "at40000"))]
        lines.append(f"  {k:16s} u {uu:.2f} | {S6.lower(comp['unmoved'], k):.2f} / {S6.lower(comp['matched'], k):.2f} | "
                     f"{row[0]} | {row[1]}")
    a = sm["u171"]
    lines.append(f"rule U171 (untied at 40,000): {a['passed']} of {a['runs']} runs pass; floors hold a median "
                 f"{a['floor_fraction']:.0%}: {a['verdict']}")
    d = sm["d171"]
    lines.append(f"rule D171 (untied - B80 held at 40,000, by seed {', '.join(u)}): "
                 f"{' '.join(f'{x:+d}' for x in d['diffs'])}; median "
                 f"{d['median']:+.1f}: {d['verdict']}" if d["diffs"] else "rule D171: no pairs")
    lines.append("-- described")
    for arm, name in (("untied", "untied"), ("ref", "B80")):
        per = "; ".join(f"{f} {'/'.join(map(str, sm['factors'][arm][f]))}" for f in FACTORS)
        lines.append(f"  {name} entries held per factor by seed, 40,000: {per}")
    per = "; ".join(f"{f} {'/'.join(map(str, sm['factors_20000'][f]))}" for f in FACTORS)
    b20 = " ".join(str(old[s]["held_20000_n"]) for s in u if s in old)
    lines.append(f"  at 20,000: untied held {' '.join(str(r['held_20000_n']) for r in u.values())} (stage 167's B, "
                 f"same seeds: {b20 or '?'}); per factor: {per}")
    for arm, name in (("untied", "untied"), ("ref", "B80")):
        sh = "; ".join(f"{f} {np.median([x['shares'][f] for x in report['arms'][arm].values()]):.2f}" for f in FACTORS)
        kind = "trained" if arm == "untied" else "at40000"
        g09 = " ".join(f"{S2.share(x['reads'][kind], step_a, G09_BURDEN):.2f}" for x in report["arms"][arm].values())
        lines.append(f"  {name} share of u at 40,000, median over a factor's entries then seeds: {sh}; "
                     f"{G09_BURDEN} by seed: {g09}")
    parcels = sorted({k.split("|")[0] for k in ents})
    pp = "; ".join(f"{c} {'/'.join(str(r['per_parcel'][c][0]) for r in u.values())} vs "
                   f"{'/'.join(str(r['per_parcel'][c][0]) for r in ref.values())} of {next(iter(u.values()))['per_parcel'][c][1]}"
                   for c in parcels)
    lines.append(f"  held per parcel by seed, untied vs B80: {pp}")
    def med(xs, s):
        vals = [x[s] for x in xs if s in x]
        return f"{np.median(vals):.2f}" if vals else "-"

    for f in list(SERIES) + ["g09_burden"]:
        ur = [r["record"][f] for r in u.values() if "record" in r]
        rr = [r["record"][f] for r in ref.values() if "record" in r]
        steps = [s for s in ("10000", "20000", "30000", "40000") if any(s in x for x in ur + rr)]
        if steps:
            txt = " ".join(f"{int(s) // 1000}k {med(ur, s)}/{med(rr, s)}" for s in steps)
            lines.append(f"  training record, {f} (ridge R2, full factor, lower view; untied/B80, medians over seeds): {txt}")
    for arm, name in (("untied", "untied"), ("ref", "B80")):
        jt = "; ".join(f"{f} " + " ".join(f"{min(x['joint'][f][v] for v in S6.VIEWS):.2f}"
                                          for x in report["arms"][arm].values()) for f in JOINT)
        lines.append(f"  {name} joint read (all its entry parcels' blocks together, stage 168's E5; lower view, by "
                     f"seed): {jt}")
    lines.append(f"  width (TwoNN per block, median): untied {sm['width']['untied']:.2f} (at 20,000 "
                 f"{sm['width']['untied_20000']:.2f}); B80 at 40,000 {sm['width']['ref']:.2f}")
    lines.append(f"  without {S7.RELAXED_DROP} as a must entry: untied {sum(r['relaxed_passes'] for r in u.values())} of "
                 f"{len(u)} runs pass")
    for arm, kind, name in (("untied", "trained", "untied"), ("ref", "at40000", "B80")):
        shares = [S7.matched_share(x["reads"][kind], comp, pairs) for x in report["arms"][arm].values()]
        lines.append(f"  matched width ({S7.MATCHED} components): {name} blocks read a median "
                     f"{np.median([v for v, _ in shares]):.2f} of them ({shares[0][1]} entries where they read >= .10)")
    lines.append(f"  T166's reading: components drop {sm['component_drop']:+.3f} (level {sm['component_level']:.2f}); "
                 f"untied drops {sm['block_drop']:+.3f} (level {sm['block_level']:.2f}): {sm['t166']}")
    gaps = " ".join(f"{r['floor_max_gap']:.3f}" for r in u.values())
    lines.append(f"  the floor: B80's untrained export holds {' '.join(str(r['floor_held_n']) for r in u.values())}; "
                 f"the untied arm's own holds {' '.join(str(r['own_floor_held_n']) for r in u.values())}; largest read "
                 f"difference between the two by seed {gaps}")
    for s, x in u.items():
        parts = []
        if "last" in x:
            lo = x["last"]["loss"]
            others = [v for k, v in lo.items() if k not in ("mean", "g09")]
            parts.append(f"loss {x['curves']['loss_first']:.2f} -> {lo['mean']:.2f}; g09 {lo['g09']:.2f} (others "
                         f"{min(others):.2f}-{max(others):.2f}); g09 cross-view r {x['last']['cross_view_r']['g09']:.2f}")
        rl = ref[s].get("last")
        if rl:
            parts.append(f"B80 at 40,000: loss {rl['loss']['mean']:.2f}; g09 {rl['loss']['g09']:.2f}; g09 cross-view r "
                         f"{rl['cross_view_r']['g09']:.2f}")
        if "moves" in x:
            mv = "; ".join(f"{st // 1000 if int(st) >= 1000 else st}{'k' if int(st) >= 1000 else ''}: median "
                           f"{np.median(list(m.values())):.3f}, g09 {m['g09']:.3f}, range {min(m.values()):.3f}-"
                           f"{max(m.values()):.3f}" for st, m in ((int(k), v) for k, v in x["moves"].items()))
            parts.append(f"backbones moved from the shared start (relative) {mv}")
        if parts:
            lines.append(f"  s{s}: " + "; ".join(parts))
    lines.append("  the share of clipped steps: not recorded by the trainer, so not described")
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
    s.add_argument("--ref-dir", type=Path, default=STAGE172 / "exports")
    s.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    s.add_argument("--jobs", type=int, default=6)
    s.add_argument("--untied-runs", default=str(S6.D / "runs" / f"{UNTIED_PREFIX}_s{{seed}}"))
    s.add_argument("--ref-runs", default=str(S6.D / "runs" / f"{REF_PREFIX}_s{{seed}}"))
    s.add_argument("--keep-step", type=int, default=20000)
    r = sub.add_parser("rules")
    r.add_argument("out", type=Path)
    r.add_argument("--summary", type=Path)
    a = p.parse_args(argv)
    if a.cmd == "score":
        score(a.out, a.folder, a.ref_dir, a.seeds, a.jobs, a.untied_runs, a.ref_runs, a.keep_step)
    else:
        rules(a.out, a.summary)


if __name__ == "__main__":
    sys.exit(main())

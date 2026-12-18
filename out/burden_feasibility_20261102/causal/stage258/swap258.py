"""Stage 258 (rules in causal/stage258/NOTES.md, written 17 Dec 22:30 before any code or result): where did stage 248's
swapped-in neighbours sit?

Of a subject's 31 neighbours under TailCode's stored BatchNorm gauge (the code-batch rebuild's), the swapped-in ones are
those not among its 31 neighbours under the recomputed gauge (the exports'). Stage 248's K (a median of all 31 ranks)
cannot see them (its correction 1); this reads their own ranks in the recomputed code, their distances against the
subject's 31st nearest, and the same for stage 248's gauge-noise resamples and for training's drift.

  python swap258.py measure OUT.json --bank BANK --anchor STAGE248_SCORE.json [--described-groups G,...]
      [--device cpu] [--threads N] --group NAME STEPS RUN [RUN ...] [--group ...]
  python swap258.py rules SCORE.json [--summary rules.txt]

STEPS is a comma-separated list of checkpoint steps (RUN/model_STEP.pt) or "final" (RUN/model.pt). Groups, runs and
steps must come in stage 248's order, so that the gauge-noise resamples are stage 248's (seed 248, drawn in order).
Gate G0 compares every stage 248 figure this job recomputes with the anchor; --described-groups names groups whose G0
is described, not gated (C, run on a GPU). Only training subjects are read. Everything written is aggregate.

Run from the repo root with this folder, stage 248's folder, the trainer copy's folder (stage 220's) and the stage root
first on PYTHONPATH, so that `warm` is the trainer copy and `overlap248` is stage 248's.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

import overlap248 as o248

NEIGHBOURS = o248.NEIGHBOURS  # 31
RESAMPLES = o248.RESAMPLES  # 20
RULE_STEPS = o248.RULE_STEPS  # 2,000-18,000
NEAR = 62  # R258 "near": S <= 62 (twice the batch)
FAR = 112  # R258 "far": S >= 112 (a tenth of the training subjects)
MAJORITY = 5  # of the nine checkpoints
SEEDS_NEEDED = 2  # of three seeds
SCALE_RANKS = (62, 112, 560)
EXACT = 1e-12  # G0: figures computed the same way
MEAN_TOLERANCE = 1e-3  # G0: O's and K's means
TOP1_TOLERANCE = 2e-3  # G0: top-1 on all training subjects
ID_PATTERN = o248.ID_PATTERN


# ---------------------------------------------------------------- swaps (numpy only)


def swapped_pairs(a, b):
    """(rows, columns): every j in a[i] that is not in b[i] (both subject-by-neighbour)."""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        raise ValueError(f"neighbour matrices differ in shape: {a.shape} {b.shape}")
    rows, cols = [], []
    for i, (x, y) in enumerate(zip(a, b)):
        out = np.setdiff1d(x, y, assume_unique=True)
        rows.append(np.full(len(out), i))
        cols.append(out)
    return np.concatenate(rows).astype(np.int64), np.concatenate(cols).astype(np.int64)


def distance_matrix(features):
    """Euclidean distances on the columns standardized as cb.nearest_neighbours does (the rebuild's distances)."""
    import data.cluster_batches as cb

    z = cb.standardize(features)
    squares = (z * z).sum(1)
    d2 = squares[:, None] + squares[None, :] - 2 * z @ z.T
    return np.sqrt(np.clip(d2, 0, None))


def by_rank(ranks):
    """order[i, r]: the subject at rank r of row i (order[i, 0] = i)."""
    return np.argsort(ranks, axis=1, kind="stable")


def swap_summary(r, ratio=None):
    """The swapped-in subjects' ranks (and distance ratios) summarized; count 0 when nothing was swapped."""
    r = np.asarray(r, dtype=np.float64)
    out = {"count": int(r.size)}
    if not r.size:
        return out | {k: None for k in ("median", "q75", "q90", "mean", "share_le_62", "share_le_112")}
    out |= {
        "median": float(np.median(r)),
        "q75": float(np.quantile(r, 0.75)),
        "q90": float(np.quantile(r, 0.9)),
        "mean": float(r.mean()),
        "share_le_62": float(np.mean(r <= NEAR)),
        "share_le_112": float(np.mean(r <= FAR)),
    }
    if ratio is not None:
        out |= {"ratio_median": float(np.median(ratio)), "ratio_q90": float(np.quantile(ratio, 0.9))}
    return out


def per_subject_summary(values):
    v = np.asarray(values, dtype=np.float64)
    return {"median": float(np.median(v)), "q90": float(np.quantile(v, 0.9)), "mean": float(v.mean())}


def swap_measures(ranks, dist, nn_s, nn_r):
    """S and the described measures of stored-gauge neighbours nn_s against recomputed-gauge neighbours nn_r."""
    order = by_rank(ranks)
    rows = np.arange(len(ranks))
    d31 = dist[rows, order[:, NEIGHBOURS]]
    i, j = swapped_pairs(nn_s, nn_r)
    held = np.take_along_axis(ranks, np.asarray(nn_s), axis=1)
    out = {
        "swapped": swap_summary(ranks[i, j], dist[i, j] / d31[i]),
        "reach": per_subject_summary(held.max(1)),
        "mean_rank": per_subject_summary(held.mean(1)),
        "distance_scale": {f"rank{k}": float(np.median(dist[rows, order[:, k]] / d31))
                           for k in SCALE_RANKS if k < len(ranks)},
    }
    return out, order


# ---------------------------------------------------------------- one checkpoint (torch)


def measure_checkpoint(pool, train, rng):
    """Stage 248's figures (for G0) and this stage's, from one Coded pass over the training subjects."""
    import data.cluster_batches as cb
    import torch
    import warm

    fresh = o248.recomputed_pool(pool, train)
    stored = [np.concatenate(train.stored[v]) for v in range(2)]
    recomputed = o248.gauged_codes(fresh, train.ungauged)
    joined = np.concatenate(recomputed, 1)
    nn_s = cb.nearest_neighbours(np.concatenate(stored, 1), NEIGHBOURS)
    nn_r = cb.nearest_neighbours(joined, NEIGHBOURS)
    ranks = o248.rank_matrix(joined)
    dist = distance_matrix(joined)
    o = o248.overlap_per_subject(nn_s, nn_r)
    k = o248.median_rank_per_subject(ranks, nn_s)
    row = {
        "subjects": int(train.n),
        "overlap": o248.summary(o),
        "share_overlap_le_half": float(np.mean(o <= 0.5)),
        "rank": o248.summary(k),
        "intended_rank": float(np.median(o248.median_rank_per_subject(ranks, nn_r))),
    }
    measures, order = swap_measures(ranks, dist, nn_s, nn_r)
    row |= measures
    d31 = dist[np.arange(len(dist)), order[:, NEIGHBOURS]]
    pooled = [torch.cat(train.ungauged[v]) for v in range(2)]
    boot_o, boot_k, boot_r, boot_q, boot_med = [], [], [], [], []
    for _ in range(RESAMPLES):  # stage 248's draws, in stage 248's order
        rows = rng.integers(0, train.n, train.n)
        nn_b = cb.nearest_neighbours(np.concatenate(o248.bootstrap_codes(pool, pooled, rows), 1), NEIGHBOURS)
        boot_o.append(float(np.median(o248.overlap_per_subject(nn_b, nn_r))))
        boot_k.append(float(np.median(o248.median_rank_per_subject(ranks, nn_b))))
        bi, bj = swapped_pairs(nn_b, nn_r)
        boot_r.append(ranks[bi, bj])
        boot_q.append(dist[bi, bj] / d31[bi])
        if bi.size:
            boot_med.append(float(np.median(ranks[bi, bj])))
    row["gauge_noise"] = {
        "overlap_lowest": min(boot_o),
        "overlap_median": float(np.median(boot_o)),
        "rank_highest": max(boot_k),
        "rank_median": float(np.median(boot_k)),
    }
    row["gauge_noise_swapped"] = swap_summary(np.concatenate(boot_r), np.concatenate(boot_q)) | {
        "resample_median_highest": max(boot_med) if boot_med else None
    }
    row["top1_train_all"] = {
        "stored": warm.cross_view_top1(*stored)["mean"],
        "recomputed": warm.cross_view_top1(*recomputed)["mean"],
    }
    return row, nn_r, ranks.astype(np.int16)


# ---------------------------------------------------------------- gate G0 (numpy only)

G0_EXACT = [("overlap", "median"), ("overlap", "q25"), ("overlap", "q75"), ("rank", "median"), ("rank", "q25"),
            ("rank", "q75"), ("share_overlap_le_half",), ("intended_rank",), ("gauge_noise", "overlap_lowest"),
            ("gauge_noise", "overlap_median"), ("gauge_noise", "rank_highest"), ("gauge_noise", "rank_median")]
G0_CLOSE = [(("overlap", "mean"), MEAN_TOLERANCE), (("rank", "mean"), MEAN_TOLERANCE),
            (("top1_train_all", "stored"), TOP1_TOLERANCE), (("top1_train_all", "recomputed"), TOP1_TOLERANCE)]


def pick(d, path):
    for key in path:
        d = d[key]
    return d


def g0_checkpoint(mine, theirs):
    """G0 at one checkpoint: (passes, failures, largest difference per figure)."""
    failures, largest = [], {}
    for path, tolerance in [(p, EXACT) for p in G0_EXACT] + G0_CLOSE:
        name = ".".join(path)
        try:
            diff = abs(float(pick(mine, path)) - float(pick(theirs, path)))
        except (KeyError, TypeError):
            failures.append(f"{name}: missing")
            continue
        largest[name] = diff
        if not diff <= tolerance:
            failures.append(f"{name}: {pick(mine, path)} against {pick(theirs, path)}")
    return not failures, failures, largest


def gate_g0(score, anchor):
    """Fill every checkpoint's and run's G0 against stage 248's score (anchor)."""
    for gname, group in score["groups"].items():
        for run_name, run in group["runs"].items():
            ref = anchor.get("groups", {}).get(gname, {}).get("runs", {}).get(run_name)
            for step, row in run["checkpoints"].items():
                theirs = None if ref is None else ref["checkpoints"].get(step)
                if theirs is None:
                    row["G0"] = {"passes": False, "failures": ["no stage 248 figure for this checkpoint"]}
                    continue
                ok, failures, largest = g0_checkpoint(row, theirs)
                row["G0"] = {"passes": bool(ok), "failures": failures, "largest": largest}
            failures = []
            for step, d in run["drift"].items():
                theirs = None if ref is None else ref.get("drift", {}).get(step)
                if theirs is None or not abs(d["overlap_median"] - theirs) <= EXACT:
                    failures.append(f"drift {step}: {d['overlap_median']} against {theirs}")
            run["G0_drift"] = {"passes": not failures, "failures": failures}


# ---------------------------------------------------------------- measure


def measure(args):
    import torch
    import warm

    torch.set_num_threads(args.threads)
    groups = []
    for spec in args.group:
        if len(spec) < 3:
            raise SystemExit("--group needs NAME STEPS RUN [RUN ...]")
        name, steps, runs = spec[0], spec[1], [Path(r) for r in spec[2:]]
        steps = ["final"] if steps == "final" else [int(s) for s in steps.split(",")]
        groups.append((name, steps, runs))
    described = set(filter(None, (args.described_groups or "").split(",")))
    unknown = described - {g[0] for g in groups}
    if unknown:
        raise SystemExit(f"--described-groups names no group: {sorted(unknown)}")
    anchor = json.loads(Path(args.anchor).read_text())
    bank_root = Path(args.bank).resolve()
    entries, setting = [], None
    for name, steps, runs in groups:
        for run in runs:
            report, residual, checkpoints = o248.load_checkpoints(run, steps, args.device)
            a = report["args"]
            if Path(a["bank"]).resolve() != bank_root:
                raise SystemExit(f"{run.name} was trained on {a['bank']}, not {args.bank}")
            this = (a["t1key"], residual)
            if setting not in (None, this):
                raise SystemExit(f"{run.name}: t1key/residual {this} differ from the other runs' {setting}")
            setting = this
            if int(a.get("code_neighbours", NEIGHBOURS)) != NEIGHBOURS:
                raise SystemExit(f"{run.name} rebuilt with {a.get('code_neighbours')} neighbours, not {NEIGHBOURS}")
            for step, model, pool in checkpoints:
                entries.append({"group": name, "run": run.name, "step": int(step), "model": model, "pool": pool})
    t1key, residual = setting
    train = warm.Bank(str(bank_root), "train", t1key, None, residual, real=True)
    print(f"{len(entries)} checkpoints; {len(train)} training subjects; device {args.device}, {args.threads} threads",
          flush=True)
    coded = o248.one_pass(train, [(e["step"], e["model"], e["pool"]) for e in entries], args.device,
                          label="training subjects")
    out = {"stage": 258, "written": time.strftime("%Y-%m-%d %H:%M"), "torch": torch.__version__,
           "threads": args.threads, "device": args.device, "bank": str(args.bank), "neighbours": NEIGHBOURS,
           "resamples": RESAMPLES, "anchor": str(args.anchor), "described_groups": sorted(described), "groups": {}}
    rng = np.random.default_rng(o248.SEED)
    kept = {}
    for e, c in zip(entries, coded):
        row, nn_r, ranks = measure_checkpoint(e["pool"], c, rng)
        row = {"step": e["step"]} | row
        runs = out["groups"].setdefault(e["group"], {"runs": {}})["runs"]
        runs.setdefault(e["run"], {"checkpoints": {}})["checkpoints"][str(e["step"])] = row
        kept[(e["group"], e["run"], e["step"])] = (nn_r, ranks)
        s = row["swapped"]
        print(f"{e['group']} {e['run']} step {e['step']}: O {row['overlap']['median']:.3f}, K {row['rank']['median']:.1f}"
              f" | swapped {s['count']}, S {s['median']}, S90 {s['q90']}", flush=True)
    for gname, group in out["groups"].items():
        for run_name, run in group["runs"].items():
            steps = sorted(int(s) for s in run["checkpoints"])
            run["drift"] = {}
            for s, t in zip(steps, steps[1:]):
                (nn_s, ranks_s), (nn_t, _) = kept[(gname, run_name, s)], kept[(gname, run_name, t)]
                i, j = swapped_pairs(nn_t, nn_s)
                run["drift"][str(s)] = {
                    "overlap_median": float(np.median(o248.overlap_per_subject(nn_s, nn_t))),
                    "entered": swap_summary(ranks_s[i, j].astype(np.int64)),
                }
    gate_g0(out, anchor)
    text = json.dumps(out, indent=1)
    if ID_PATTERN.search(text):
        raise SystemExit("the report holds a subject ID; not written")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(text)
    print("wrote", args.out, flush=True)
    return 0


# ---------------------------------------------------------------- the rules (numpy only)


def read_rules(score, group="cv"):
    """R258 on group A's nine rebuild checkpoints, after gate G0."""
    g = score["groups"].get(group)
    if g is None:
        return {"R258": None, "why": f"no group {group}"}
    failures = []
    for run_name, run in g["runs"].items():
        for step, row in run["checkpoints"].items():
            if not row.get("G0", {}).get("passes"):
                failures.append(f"{run_name} step {step}: {row.get('G0', {}).get('failures')}")
        if not run.get("G0_drift", {}).get("passes"):
            failures.append(f"{run_name} drift: {run.get('G0_drift', {}).get('failures')}")
    if failures:
        return {"R258": None, "why": "gate G0 fails in A: no reading", "failures": failures}
    per_run, near, far_runs = {}, True, 0
    for run_name, run in g["runs"].items():
        rows = run["checkpoints"]
        missing = [s for s in RULE_STEPS if str(s) not in rows]
        if missing:
            return {"R258": "incomplete", "why": f"{run_name} lacks steps {missing}"}
        s_values = {s: rows[str(s)]["swapped"]["median"] for s in RULE_STEPS}
        # a checkpoint with nothing swapped has no swapped-in subject beyond the batch: it counts as near, never far
        near &= all(v is None or v <= NEAR for v in s_values.values())
        far_count = sum(v is not None and v >= FAR for v in s_values.values())
        far_runs += far_count >= MAJORITY
        per_run[run_name] = {"S": s_values, "far_checkpoints": far_count}
    verdict = "near" if near else "far" if far_runs >= SEEDS_NEEDED else "in between"
    return {"R258": verdict, "per_run": per_run}


def gate_line(group, described):
    bad = [f"{r} {s}" for r, run in group["runs"].items() for s, row in run["checkpoints"].items()
           if not row.get("G0", {}).get("passes")]
    bad += [f"{r} drift" for r, run in group["runs"].items() if not run.get("G0_drift", {}).get("passes")]
    if not bad:
        return "G0 passes"
    return ("G0 differs (described)" if described else "G0 FAILS: withheld") + f" at {', '.join(bad)}"


def fmt(v, spec):
    return "  –  " if v is None else format(v, spec)


def rules(args):
    score = json.loads(Path(args.score).read_text())
    result = read_rules(score)
    described = set(score.get("described_groups", []))
    lines = [f"stage 258 rules ({score['written']}, {score['device']}, {score['threads']} threads)",
             f"R258: {result['R258']}" + (f" ({result['why']})" if result.get("why") else ""), ""]
    for gname, group in score["groups"].items():
        lines.append(f"[{gname}] {gate_line(group, gname in described)}")
        withheld = gname not in described and gname != "cv" and not gate_line(group, False).startswith("G0 passes")
        lines.append("  step: O | S (gauge noise S_b; drift S_T) | S90 | F62 F112 | ratio med q90 | reach med q90 | "
                     "mean rank | swaps")
        for run_name, run in group["runs"].items():
            lines.append(f"  {run_name}")
            if withheld:
                lines.append("    withheld")
                continue
            for step in sorted(run["checkpoints"], key=int):
                r = run["checkpoints"][step]
                s, b = r["swapped"], r["gauge_noise_swapped"]
                d = run["drift"].get(step, {}).get("entered", {})
                lines.append(
                    f"  {int(step):6d}: {r['overlap']['median']:.3f} | {fmt(s['median'], '5.0f')} "
                    f"({fmt(b['median'], '4.0f')}; {fmt(d.get('median'), '4.0f')}) | {fmt(s['q90'], '5.0f')} | "
                    f"{fmt(s['share_le_62'], '.2f')} {fmt(s['share_le_112'], '.2f')} | "
                    f"{fmt(s.get('ratio_median'), '.3f')} {fmt(s.get('ratio_q90'), '.3f')} | "
                    f"{r['reach']['median']:5.0f} {r['reach']['q90']:5.0f} | {r['mean_rank']['median']:6.1f} | "
                    f"{s['count']}")
            scale = next(iter(run["checkpoints"].values()))["distance_scale"]
            lines.append("    distance at rank 62 / 112 / 560 over the 31st (first checkpoint): "
                         + " / ".join(f"{scale.get(f'rank{k}', float('nan')):.3f}" for k in SCALE_RANKS))
        lines.append("")
    text = "\n".join(lines) + "\n"
    if ID_PATTERN.search(text):
        raise SystemExit("the summary holds a subject ID; not written")
    score["rules"] = result
    Path(args.score).write_text(json.dumps(score, indent=1))
    if args.summary:
        Path(args.summary).write_text(text)
    print(text, end="")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    m = sub.add_parser("measure")
    m.add_argument("out")
    m.add_argument("--bank", required=True)
    m.add_argument("--anchor", required=True)
    m.add_argument("--described-groups", default="")
    m.add_argument("--device", default="cpu")
    m.add_argument("--threads", type=int, default=8)
    m.add_argument("--group", nargs="+", action="append", required=True)
    r = sub.add_parser("rules")
    r.add_argument("score")
    r.add_argument("--summary")
    args = p.parse_args(argv)
    return measure(args) if args.command == "measure" else rules(args)


if __name__ == "__main__":
    sys.exit(main())

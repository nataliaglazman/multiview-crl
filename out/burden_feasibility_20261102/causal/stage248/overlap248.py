"""Stage 248 (rules in causal/stage248/NOTES.md, written 17 Dec 10:40 before any code or result): do the recipe's code
batches pick other neighbours under TailCode's stored BatchNorm gauge than under the gauge recomputed on the clean
training images (stage 73's recalibrated_pool, which every export uses)?

  python overlap248.py measure OUT.json --bank BANK [--logs DIR|-] [--device cpu] [--threads N] [--tf32-groups G,...]
      --group NAME EXPORTS STEPS RUN [RUN ...] [--group ...]
  python overlap248.py rules SCORE.json [--summary rules.txt]

STEPS is a comma-separated list of checkpoint steps (RUN/model_STEP.pt) or "final" (RUN/model.pt). EXPORTS is a folder
holding RUN_NAME.npz (adni_width.export's format) or "-" for none. --logs is a folder holding RUN_NAME.log (the training
log) or "-" for none; without logs no validation images are read and gate G1 is not computed (part C, synthetic).
--tf32-groups names the groups whose exports were made on Ampere GPUs with cuDNN's TF32 convolutions (stage 131's, on
A100s): their recomputed gauge statistics are described, not gated (amendment A1).

Each batch of images is read once and passed through every checkpoint. Per checkpoint the backbone runs once; both
gauges are applied to the same pooled features, exactly as features() and recalibrated_pool() would (the stand-in test
checks equality). Everything written is aggregate: no subject index or ID.

Run from the repo root with this folder, the trainer copy's folder (stage 220's) and the stage root first on
PYTHONPATH, so that `warm` is the trainer copy.
"""

import argparse
import copy
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

NEIGHBOURS = 31  # --code-neighbours of the recipe
RESAMPLES = 20  # bootstrap resamples of the gauge (gauge noise)
SEED = 248
RULE_STEPS = tuple(range(2000, 18001, 2000))  # A: the nine checkpoints whose state a rebuild used (steps 2,001-18,001)
G1_TOLERANCE = 0.01
G2_STORED = 1e-6  # stored statistics: largest |difference| (both come from the same checkpoint file; amendment A1)
G2_MEAN = 1e-3  # recomputed statistics, exports made without TF32: largest |mean difference| in recomputed SDs
G2_VAR = 1e-3  # and largest |variance ratio - 1|
G2_OVERLAP = 0.99  # mean overlap of the export's neighbours with this job's recomputed-gauge neighbours
SAME_MARGIN = 0.05  # R248a "same": O >= N_b - .05
MOSTLY = 0.50  # R248a "mostly different": O <= .50
NEAR = 31  # R248b "near": K <= 31
FAR = 112  # R248b "far": K >= 112
MAJORITY = 5  # of the nine checkpoints
SEEDS_NEEDED = 2  # of three seeds
ID_PATTERN = re.compile(r"[0-9]{3}_S_[0-9]{3,5}")


# ---------------------------------------------------------------- neighbours, overlap and rank (numpy only)


def overlap_per_subject(a, b):
    """Per subject, the share of row a[i]'s neighbours that are also in b[i] (both subject-by-neighbour)."""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        raise ValueError(f"neighbour matrices differ in shape: {a.shape} {b.shape}")
    return np.array([len(np.intersect1d(x, y, assume_unique=True)) for x, y in zip(a, b)]) / a.shape[1]


def rank_matrix(features):
    """ranks[i, j]: j's rank among i's others by Euclidean distance on the columns standardized as
    cb.nearest_neighbours does (1 = nearest other subject; the subject itself gets 0)."""
    import data.cluster_batches as cb

    z = cb.standardize(features)
    squares = (z * z).sum(1)
    d = squares[:, None] + squares[None, :] - 2 * z @ z.T
    np.fill_diagonal(d, -np.inf)
    order = np.argsort(d, axis=1, kind="stable")
    ranks = np.empty_like(order)
    rows = np.arange(len(d))[:, None]
    ranks[rows, order] = np.arange(d.shape[1])[None, :]
    return ranks


def median_rank_per_subject(ranks, neighbours):
    """Per subject, the median rank (in ``ranks``) of its listed neighbours."""
    return np.median(np.take_along_axis(ranks, np.asarray(neighbours), axis=1), axis=1)


def summary(values):
    v = np.asarray(values, dtype=np.float64)
    return {
        "median": float(np.median(v)),
        "mean": float(v.mean()),
        "q25": float(np.quantile(v, 0.25)),
        "q75": float(np.quantile(v, 0.75)),
    }


# ---------------------------------------------------------------- the training logs (gate G1)

VAL_LINE = re.compile(r"^step\s+(\d+) val top-1 ([0-9.]+) \(train ([0-9.]+)\)")
READOUT_LINE = re.compile(r"^step\s+(\d+) readouts: .*recalibrated top-1 ([0-9.]+)")


def log_values(path):
    """{step: {"val": .., "train": .., "recalibrated": ..}} from a --real training log."""
    out = {}
    for line in Path(path).read_text().splitlines():
        m = VAL_LINE.match(line)
        if m:
            out.setdefault(int(m.group(1)), {}).update(val=float(m.group(2)), train=float(m.group(3)))
        m = READOUT_LINE.match(line)
        if m:
            out.setdefault(int(m.group(1)), {})["recalibrated"] = float(m.group(2))
    return out


# ---------------------------------------------------------------- the network side (torch)


def load_checkpoints(run, steps, device):
    """[(step, model, pool)] for one run: code_audit.load_run's architecture with each checkpoint's state loaded."""
    import code_audit
    import torch

    report, model, pool, residual, final_step = code_audit.load_run(run, device)
    if pool is None:
        raise SystemExit(f"{run.name}: the code must come from TailCode's head")
    out = []
    for step in steps:
        if step == "final":
            out.append((final_step, model, pool))
            continue
        state = torch.load(run / f"model_{step:05d}.pt", map_location="cpu")
        if int(state["step"]) != step:
            raise SystemExit(f"{run.name}/model_{step:05d}.pt holds step {state['step']}")
        m, p = copy.deepcopy(model), copy.deepcopy(pool)
        m.load_state_dict(state["model"])
        p.load_state_dict(state["pool"])
        out.append((step, m.to(device).eval(), p.to(device).eval()))
    return report, residual, out


class Coded:
    """One checkpoint's pass over one bank: ungauged pooled features per batch and view, the stored-gauge codes, and
    the double-precision sums recalibrated_pool accumulates."""

    def __init__(self):
        self.ungauged = [[], []]
        self.stored = [[], []]
        self.total = [0.0, 0.0]
        self.squares = [0.0, 0.0]
        self.n = 0


def one_pass(bank, checkpoints, device, batch=32, label="", every=8):
    """Every checkpoint's Coded for ``bank``, reading each batch of images once."""
    import torch

    coded = [Coded() for _ in checkpoints]
    start, batches = time.time(), (len(bank) + batch - 1) // batch
    with torch.no_grad():
        for b, first in enumerate(range(0, len(bank), batch)):
            x = bank.images(np.arange(first, min(first + batch, len(bank))), device)
            for (_, model, pool), c in zip(checkpoints, coded):
                maps = model._encode(x, 2, None)
                for view, part in enumerate(maps.chunk(2)):
                    pooled = pool.ungauged(part, view, update=False)
                    c.ungauged[view].append(pooled)
                    c.stored[view].append(pool.head(pool.gauges[view](pooled))[:, : pool.units].cpu().numpy())
                    c.total[view] = c.total[view] + pooled.double().sum(0)
                    c.squares[view] = c.squares[view] + pooled.double().square().sum(0)
                c.n += len(x) // 2
            if label and ((b + 1) % every == 0 or b + 1 == batches):
                print(f"{label}: batch {b + 1}/{batches}, {time.time() - start:.0f}s", flush=True)
    return coded


def recomputed_pool(pool, coded):
    """recalibrated_pool's result from a pass's sums: a copy of ``pool`` whose gauges hold the mean and variance of the
    pooled features over every subject of the pass (the same arithmetic as warm.recalibrated_pool)."""
    from torch import nn

    fresh = copy.deepcopy(pool).eval()
    for view, gauge in enumerate(fresh.gauges):
        mean = coded.total[view] / coded.n
        var = (coded.squares[view] / coded.n - mean.square()).clamp_min(0)
        kept_mean, kept_var = (
            (gauge.running_mean, gauge.running_var) if isinstance(gauge, nn.BatchNorm1d) else (gauge.mean, gauge.var)
        )
        kept_mean.copy_(mean.to(kept_mean.dtype))
        kept_var.copy_(var.to(kept_var.dtype))
    return fresh


def gauged_codes(pool, ungauged):
    """Per view, the codes of the stored pooled features under ``pool``'s gauges, batch by batch as features() runs."""
    import torch

    with torch.no_grad():
        return [
            np.concatenate([pool.head(pool.gauges[v](u))[:, : pool.units].cpu().numpy() for u in ungauged[v]])
            for v in range(2)
        ]


def gauge_statistics(pool):
    from torch import nn

    kept = [(g.running_mean, g.running_var) if isinstance(g, nn.BatchNorm1d) else (g.mean, g.var) for g in pool.gauges]
    return [np.stack([s[i].double().cpu().numpy() for s in kept]) for i in range(2)]  # mean (2, W), var (2, W)


def bootstrap_codes(pool, pooled, rows):
    """Per view, every subject's code under a gauge whose statistics come from the subjects ``rows`` (a resample)."""
    import torch
    import torch.nn.functional as F

    out = []
    with torch.no_grad():
        for v in range(2):
            sample = pooled[v][torch.as_tensor(rows, device=pooled[v].device)].double()
            mean = sample.mean(0)
            var = (sample.square().mean(0) - mean.square()).clamp_min(0)
            g = pool.gauges[v]
            gauged = F.batch_norm(pooled[v], mean.to(pooled[v].dtype), var.to(pooled[v].dtype), training=False, eps=g.eps)
            out.append(pool.head(gauged)[:, : pool.units].cpu().numpy())
    return out


# ---------------------------------------------------------------- one checkpoint's measures


def measure_checkpoint(pool, train, val, log, export, step, seen, rng, tf32=False):
    """Every measure of one checkpoint. ``train`` and ``val`` are Coded passes (val may be None); ``log`` the training
    log's values at this step (or None); ``export`` an export's arrays if it is of this checkpoint (or None); ``tf32``
    if that export was made with TF32 convolutions (its recomputed statistics are then described, not gated)."""
    import data.cluster_batches as cb
    import torch
    import warm

    fresh = recomputed_pool(pool, train)
    stored_train = [np.concatenate(train.stored[v]) for v in range(2)]
    recomputed_train = gauged_codes(fresh, train.ungauged)
    nn_s = cb.nearest_neighbours(np.concatenate(stored_train, 1), NEIGHBOURS)
    nn_r = cb.nearest_neighbours(np.concatenate(recomputed_train, 1), NEIGHBOURS)
    ranks = rank_matrix(np.concatenate(recomputed_train, 1))
    o = overlap_per_subject(nn_s, nn_r)
    k = median_rank_per_subject(ranks, nn_s)
    row = {
        "step": int(step),
        "subjects": int(train.n),
        "overlap": summary(o),
        "share_overlap_le_half": float(np.mean(o <= 0.5)),
        "rank": summary(k),
        "intended_rank": float(np.median(median_rank_per_subject(ranks, nn_r))),
    }
    pooled = [torch.cat(train.ungauged[v]) for v in range(2)]
    boot_o, boot_k = [], []
    for _ in range(RESAMPLES):
        rows = rng.integers(0, train.n, train.n)
        nn_b = cb.nearest_neighbours(np.concatenate(bootstrap_codes(pool, pooled, rows), 1), NEIGHBOURS)
        boot_o.append(float(np.median(overlap_per_subject(nn_b, nn_r))))
        boot_k.append(float(np.median(median_rank_per_subject(ranks, nn_b))))
    row["gauge_noise"] = {
        "overlap_lowest": min(boot_o),
        "overlap_median": float(np.median(boot_o)),
        "rank_highest": max(boot_k),
        "rank_median": float(np.median(boot_k)),
    }
    (ms, vs), (mr, vr) = gauge_statistics(pool), gauge_statistics(fresh)
    eps = pool.gauges[0].eps
    offsets = {}
    for v, name in enumerate(("t1", "flair")):
        shift = np.abs(ms[v] - mr[v]) / np.sqrt(vr[v] + eps)
        ratio = np.sqrt((vs[v] + eps) / (vr[v] + eps))
        offsets[name] = {
            "mean_shift_median": float(np.median(shift)),
            "mean_shift_p90": float(np.quantile(shift, 0.9)),
            "sd_ratio_median": float(np.median(ratio)),
            "sd_ratio_p10": float(np.quantile(ratio, 0.1)),
            "sd_ratio_p90": float(np.quantile(ratio, 0.9)),
        }
    row["gauge_offsets"] = offsets
    row["top1_train_all"] = {
        "stored": warm.cross_view_top1(*stored_train)["mean"],
        "recomputed": warm.cross_view_top1(*recomputed_train)["mean"],
    }
    if val is not None:
        stored_val = [np.concatenate(val.stored[v]) for v in range(2)]
        recomputed_val = gauged_codes(fresh, val.ungauged)
        mine = {
            "val": warm.cross_view_top1(*stored_val)["mean"],
            "train": warm.cross_view_top1(stored_train[0][:seen], stored_train[1][:seen])["mean"],
            "recalibrated": warm.cross_view_top1(*recomputed_val)["mean"],
        }
        g1 = {"mine": mine, "log": log}
        if log is None or set(log) != set(mine):
            g1["passes"] = False
            g1["why"] = "no complete log line at this step"
        else:
            g1["largest_difference"] = max(abs(mine[key] - log[key]) for key in mine)
            g1["passes"] = bool(g1["largest_difference"] <= G1_TOLERANCE)
        row["G1"] = g1
    if export is not None:
        e_ms, e_vs = export["gauge_stored_mean"], export["gauge_stored_var"]
        e_mr, e_vr = export["gauge_recomputed_mean"], export["gauge_recomputed_var"]
        code = np.asarray(export["code_train"], dtype=np.float64)
        nn_e = cb.nearest_neighbours(np.concatenate([code[0], code[1]], 1), NEIGHBOURS)
        g2 = {
            "stored_difference": float(max(np.max(np.abs(e_ms - ms)), np.max(np.abs(e_vs - vs)))),
            "recomputed_mean": float(np.max(np.abs(e_mr - mr) / np.sqrt(vr + eps))),
            "recomputed_var": float(np.max(np.abs((e_vr + eps) / (vr + eps) - 1))),
            "neighbour_overlap": float(np.mean(overlap_per_subject(nn_e, nn_r))),
            "tf32": bool(tf32),
        }
        recomputed_ok = g2["recomputed_mean"] <= G2_MEAN and g2["recomputed_var"] <= G2_VAR
        g2["passes"] = bool(
            g2["stored_difference"] <= G2_STORED
            and g2["neighbour_overlap"] >= G2_OVERLAP
            and (tf32 or recomputed_ok)
        )
        row["G2"] = g2
    return row, nn_r


EXPORT_KEYS = ("gauge_stored_mean", "gauge_stored_var", "gauge_recomputed_mean", "gauge_recomputed_var", "code_train",
               "meta")


def read_export(path):
    """The export's gauge statistics, training codes and metadata (never its IDs or held-out codes)."""
    if path is None or not path.exists():
        return None
    with np.load(path, allow_pickle=False) as d:
        arrays = {k: np.asarray(d[k]) for k in EXPORT_KEYS}
    arrays["meta"] = json.loads(str(arrays["meta"]))
    return arrays


def measure(args):
    import torch
    import warm

    torch.set_num_threads(args.threads)
    groups = []
    for spec in args.group:
        if len(spec) < 4:
            raise SystemExit("--group needs NAME EXPORTS STEPS RUN [RUN ...]")
        name, exports, steps, runs = spec[0], spec[1], spec[2], [Path(r) for r in spec[3:]]
        steps = ["final"] if steps == "final" else [int(s) for s in steps.split(",")]
        groups.append((name, None if exports == "-" else Path(exports), steps, runs))
    logs = None if args.logs in (None, "-") else Path(args.logs)
    tf32 = set(filter(None, (args.tf32_groups or "").split(",")))
    unknown = tf32 - {g[0] for g in groups}
    if unknown:
        raise SystemExit(f"--tf32-groups names no group: {sorted(unknown)}")
    bank_root = Path(args.bank).resolve()
    entries, setting = [], None
    for name, exports, steps, runs in groups:
        for run in runs:
            report, residual, checkpoints = load_checkpoints(run, steps, args.device)
            a = report["args"]
            if Path(a["bank"]).resolve() != bank_root:
                raise SystemExit(f"{run.name} was trained on {a['bank']}, not {args.bank}")
            this = (a["t1key"], residual, int(a.get("test_subjects", 1000)))
            if setting not in (None, this):
                raise SystemExit(f"{run.name}: t1key/residual/test_subjects {this} differ from the other runs' {setting}")
            setting = this
            if int(a.get("code_neighbours", NEIGHBOURS)) != NEIGHBOURS:
                raise SystemExit(f"{run.name} rebuilt with {a.get('code_neighbours')} neighbours, not {NEIGHBOURS}")
            log = None
            if logs is not None:
                path = logs / f"{run.name}.log"
                log = log_values(path) if path.exists() else {}
            export = read_export(None if exports is None else exports / f"{run.name}.npz")
            for step, model, pool in checkpoints:
                entries.append({"group": name, "run": run.name, "step": int(step), "model": model, "pool": pool,
                                "log": log, "export": export})
    t1key, residual, test_subjects = setting
    train = warm.Bank(str(bank_root), "train", t1key, None, residual, real=True)
    print(f"{len(entries)} checkpoints; {len(train)} training subjects; device {args.device}, {args.threads} threads",
          flush=True)
    checkpoints = [(e["step"], e["model"], e["pool"]) for e in entries]
    coded_train = one_pass(train, checkpoints, args.device, label="training subjects")
    coded_val, seen = [None] * len(entries), None
    if logs is not None:
        # warm.py --real evaluates the first --test-subjects validation subjects ("val top-1") and as many training
        # subjects ("train"), each by cross-view top-1 among them
        val = warm.Bank(str(bank_root), "val", t1key, test_subjects, residual, real=True)
        seen = len(val)
        coded_val = one_pass(val, checkpoints, args.device, label="validation subjects")
    out = {"stage": 248, "written": time.strftime("%Y-%m-%d %H:%M"), "torch": torch.__version__,
           "threads": args.threads, "device": args.device, "bank": str(args.bank), "neighbours": NEIGHBOURS,
           "resamples": RESAMPLES, "tf32_groups": sorted(tf32), "groups": {}}
    rng = np.random.default_rng(SEED)
    recomputed_neighbours = {}
    for e, ct, cv in zip(entries, coded_train, coded_val):
        log = None if e["log"] is None else e["log"].get(e["step"])
        export = e["export"] if e["export"] is not None and int(e["export"]["meta"]["step"]) == e["step"] else None
        row, nn_r = measure_checkpoint(e["pool"], ct, cv, log, export, e["step"], seen, rng, e["group"] in tf32)
        runs = out["groups"].setdefault(e["group"], {"runs": {}})["runs"]
        runs.setdefault(e["run"], {"checkpoints": {}})["checkpoints"][str(e["step"])] = row
        recomputed_neighbours[(e["group"], e["run"], e["step"])] = nn_r
        print(f"{e['group']} {e['run']} step {e['step']}: O {row['overlap']['median']:.3f} "
              f"(gauge noise lowest {row['gauge_noise']['overlap_lowest']:.3f}), K {row['rank']['median']:.1f}"
              + (f", G1 {'passes' if row['G1']['passes'] else 'FAILS'}" if "G1" in row else "")
              + (f", G2 {'passes' if row['G2']['passes'] else 'FAILS'}" if "G2" in row else ""), flush=True)
    for gname, group in out["groups"].items():
        for run_name, run in group["runs"].items():
            steps = sorted(int(s) for s in run["checkpoints"])
            run["drift"] = {
                str(s): float(np.median(overlap_per_subject(recomputed_neighbours[(gname, run_name, s)],
                                                            recomputed_neighbours[(gname, run_name, t)])))
                for s, t in zip(steps, steps[1:])
            }
    text = json.dumps(out, indent=1)
    if ID_PATTERN.search(text):
        raise SystemExit("the report holds a subject ID; not written")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(text)
    print("wrote", args.out, flush=True)
    return 0


# ---------------------------------------------------------------- the rules (numpy only)


def gate_failures(score):
    """Per group, every G1 or G2 failure (or a missing G2 for a run with logs), as text."""
    failures = {}
    for gname, group in score["groups"].items():
        found = []
        for run_name, run in group["runs"].items():
            had_g2 = False
            for step, row in run["checkpoints"].items():
                if "G1" in row and not row["G1"]["passes"]:
                    found.append(f"G1 {gname} {run_name} step {step}: {row['G1']}")
                if "G2" in row:
                    had_g2 = True
                    if not row["G2"]["passes"]:
                        found.append(f"G2 {gname} {run_name} step {step}: {row['G2']}")
            if any("G1" in row for row in run["checkpoints"].values()) and not had_g2:
                found.append(f"G2 {gname} {run_name}: no export of a measured checkpoint")
        if found:
            failures[gname] = found
    return failures


def read_rules(score, group="cv"):
    """R248a and R248b on ``group``'s runs at RULE_STEPS. Returns a dict with each seed's per-step values and the two
    verdicts (None when the group is absent or incomplete)."""
    if group not in score["groups"]:
        return None
    runs = score["groups"][group]["runs"]
    table = {}
    for run_name, run in runs.items():
        rows = {int(s): r for s, r in run["checkpoints"].items()}
        missing = [s for s in RULE_STEPS if s not in rows]
        if missing:
            return {"incomplete": f"{run_name} lacks steps {missing}"}
        table[run_name] = [
            {
                "step": s,
                "O": rows[s]["overlap"]["median"],
                "N_b": rows[s]["gauge_noise"]["overlap_lowest"],
                "K": rows[s]["rank"]["median"],
                "K_b": rows[s]["gauge_noise"]["rank_highest"],
            }
            for s in RULE_STEPS
        ]
    if len(table) < 3:
        return {"incomplete": f"{len(table)} seeds, need 3"}
    same = all(r["O"] >= r["N_b"] - SAME_MARGIN for rows in table.values() for r in rows)
    mostly = sum(sum(r["O"] <= MOSTLY for r in rows) >= MAJORITY for rows in table.values()) >= SEEDS_NEEDED
    near = all(r["K"] <= NEAR for rows in table.values() for r in rows)
    far = sum(sum(r["K"] >= FAR for r in rows) >= MAJORITY for rows in table.values()) >= SEEDS_NEEDED
    a = "same" if same else "mostly different" if mostly else "partly different"
    b = "near" if near else "far" if far else "in between"
    follows = (
        "no training arm; fix the rebuild in new trainers as hygiene"
        if a == "same"
        else "propose the training arm with written rules; note the ADNI recipe's batches were built in the stored gauge"
        if b == "far"
        else "described; the training arm is the user's choice"
    )
    return {"table": table, "R248a": a, "R248b": b, "follows": follows}


def rules(args):
    """A's gates (group cv) decide the reading; a gate failure in another group withholds only that group (A1)."""
    score = json.loads(Path(args.score).read_text())
    lines = [f"stage 248 rules ({score['written']}, {score['device']}, {score['threads']} threads)"]
    failures = gate_failures(score)
    reading = read_rules(score)
    stopped = "cv" in failures
    result = {"gates": "fail" if stopped else "pass", "failures": failures,
              "withheld": sorted(g for g in failures if g != "cv"), "reading": None if stopped else reading}
    if stopped:
        lines.append("STOPPED: a gate of A (group cv) fails, nothing is read")
        lines += ["  " + f for f in failures["cv"]]
    elif reading is None:
        lines.append("no group cv: described only")
    elif "incomplete" in reading:
        lines.append(f"STOPPED: {reading['incomplete']}")
    else:
        lines.append(f"A's gates G1 and G2 pass; R248a {reading['R248a']}; R248b {reading['R248b']}")
        lines.append(f"what follows: {reading['follows']}")
    for gname in result["withheld"]:
        lines.append(f"[{gname}] withheld: a gate fails (described groups only)")
        lines += ["  " + f for f in failures[gname]]
    for gname, group in score["groups"].items():
        if gname in failures:
            continue
        lines.append(f"\n[{gname}] step: O (gauge noise lowest) | K (gauge noise highest) | drift to next | "
                     "top-1 train stored/recomputed | log train top-1")
        for run_name, run in group["runs"].items():
            lines.append(run_name)
            for step in sorted(run["checkpoints"], key=int):
                r = run["checkpoints"][step]
                g1 = r.get("G1", {}).get("log") or {}
                lines.append(
                    f"  {int(step):6d}: O {r['overlap']['median']:.3f} ({r['gauge_noise']['overlap_lowest']:.3f}) | "
                    f"K {r['rank']['median']:6.1f} ({r['gauge_noise']['rank_highest']:5.1f}) | "
                    f"drift {run.get('drift', {}).get(step, float('nan')):.3f} | "
                    f"top-1 {r['top1_train_all']['stored']:.3f}/{r['top1_train_all']['recomputed']:.3f} | "
                    f"log {g1.get('train', float('nan')):.3f}"
                )
    text = "\n".join(lines) + "\n"
    if ID_PATTERN.search(text) or ID_PATTERN.search(json.dumps(result)):
        raise SystemExit("the reading holds a subject ID; not written")
    if args.summary:
        Path(args.summary).write_text(text)
    print(text)
    score["rules"] = result
    Path(args.score).write_text(json.dumps(score, indent=1))
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    m = sub.add_parser("measure")
    m.add_argument("out")
    m.add_argument("--bank", required=True)
    m.add_argument("--logs", default="-")
    m.add_argument("--device", default="cpu")
    m.add_argument("--threads", type=int, default=8)
    m.add_argument("--tf32-groups", default="")
    m.add_argument("--group", nargs="+", action="append", required=True)
    r = sub.add_parser("rules")
    r.add_argument("score")
    r.add_argument("--summary")
    args = p.parse_args(argv)
    return measure(args) if args.command == "measure" else rules(args)


if __name__ == "__main__":
    sys.exit(main())

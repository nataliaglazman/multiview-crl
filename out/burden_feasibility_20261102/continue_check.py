"""Stage 86 (rules in HANDOFF section 9, written before the run): stage 81's two failing 8-unit codes, continued
60,000 more steps from their 60,000-step models on Run:ai. Is seed 4's lost direction slow learning or a stable
trade? As long_check.py (stage 81), with its own folder, start and rules. Stage 86b (rules in HANDOFF section 6,
written before the run): seed 4 alone, continued 60,000 more steps from its 120,000-step model.

    python continue_check.py points [--stage 86b] RUN...        # checkpoint pseudo-runs in causal/stage86*/at/
    python continue_check.py summary [--stage 86b] DETECT.json  # trajectories, own parts and curves, and the rules
"""

import argparse
import json
import re
import shutil
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
AT = HERE / "causal" / "stage86" / "at"
START = 60_000
P = "ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1_c8_20k_plus40k_a100"
STARTS = {42: HERE / "causal" / "stage81" / "at" / f"{P}_at{START}",  # stage 81's scored 60,000-step pseudo-runs
          4: HERE / "causal" / "stage81" / "at" / f"{P}_s4_at{START}"}
STABLE_TRADE = 0.10  # seed 4's last value stays under this in both views at every checkpoint
CURVES_AT = (60_000, 90_000, 120_000)
P86 = P.replace("_plus40k_a100", "_plus40k_plus60k_a100")
CREEP = 0.15  # stage 86b: still creeping if seed 4's last value, averaged over its last two checkpoints, reaches this
STAGES = {"86": {"at": AT, "start": START, "starts": STARTS, "curves_at": CURVES_AT, "seeds": (42, 4)},
          "86b": {"at": HERE / "causal" / "stage86b" / "at", "start": 120_000,
                  "starts": {4: HERE / "causal" / "stage86" / "at" / f"{P86}_s4_at120000"},  # stage 86's, bundled
                  "curves_at": (120_000, 150_000, 180_000), "seeds": (4,)}}


def seed_of(run_name):
    match = re.search(r"_s(\d+)$", run_name)
    return int(match.group(1)) if match else 42


def points(runs, at=AT, starts=STARTS, start=START):
    """One folder per kept checkpoint (report.json copied, model.pt a link), named RUN_atTOTAL; returns LABEL=PATH
    pairs, each seed's 60,000-step start first (stage 81's pseudo-run, already bundled)."""
    at.mkdir(parents=True, exist_ok=True)
    pairs = []
    for run in map(Path, runs):
        seed = seed_of(run.name)
        pairs.append(f"cont_at{start}_s{seed}={starts[seed]}")
        for checkpoint in sorted(run.glob("model_*.pt")):
            step = int(checkpoint.stem.split("_")[1])
            if step == 0:
                continue
            total = start + step
            folder = at / f"{run.name}_at{total}"
            folder.mkdir(exist_ok=True)
            shutil.copyfile(run / "report.json", folder / "report.json")
            link = folder / "model.pt"
            if link.is_symlink() or link.exists():
                link.unlink()
            link.symlink_to(checkpoint.resolve())
            pairs.append(f"cont_at{total}_s{seed}={folder}")
    return pairs


def rules(series, start=START):
    """series: seed -> [(total, holds, last (T1, FLAIR))] sorted by total. Seed 4: repaired / stable trade /
    unresolved; seed 42: stable / lost / unstable."""
    out = {}
    for seed, rows in series.items():
        after = [r for r in rows if r[0] > start]
        held = [h for _, h, _ in after]
        if seed == 4:
            if any(all(held[i:]) for i in range(len(held))):
                out[seed] = "repaired"
            elif all(max(last) < STABLE_TRADE for _, _, last in after):
                out[seed] = "stable trade"
            else:
                out[seed] = "unresolved"
        else:
            out[seed] = "stable" if held and all(held) else "lost" if after and not held[-1] else "unstable"
    return out


def rules_86b(series, start=120_000):
    """series: seed -> [(total, holds, last (T1, FLAIR))] sorted by total: repaired (holds at some checkpoint and
    every later one), still creeping (otherwise, if its last value averaged over the last two checkpoints is at least
    CREEP in both views), or stalled."""
    out = {}
    for seed, rows in series.items():
        after = [r for r in rows if r[0] > start]
        held = [h for _, h, _ in after]
        if any(all(held[i:]) for i in range(len(held))):
            out[seed] = "repaired"
        elif len(after) >= 2 and all(np.mean([r[2][v] for r in after[-2:]]) >= CREEP for v in (0, 1)):
            out[seed] = "still creeping"
        else:
            out[seed] = "stalled"
    return out


def summary(detect_json, stage="86"):
    import pool_check  # torch and the bank only here

    cfg = STAGES[stage]

    rows = json.loads(Path(detect_json).read_text())["rows"]
    by = {}
    for label, row in rows.items():
        total, seed = re.fullmatch(r"cont_at(\d+)_s(\d+)", label).groups()
        by.setdefault(int(seed), {})[int(total)] = row
    series = {}
    for seed in sorted(by):
        print(f"seed {seed}: step, holds, last T1/FLAIR, ventricle-burden worst T1/FLAIR, rho1 | T1 own parts | the lost "
              f"direction's main weights (T1)")
        series[seed] = []
        for total, r in sorted(by[seed].items()):
            d = np.load(pool_check.POOL / f"{r['run']}.npz")
            b = np.load(pool_check.CAUSAL / f"{r['run']}.npz")
            names = json.loads(str(b["meta"]))["content_factor_names"]
            raw = b["z_content"].astype(np.float64) if total in cfg["curves_at"] else None
            s = pool_check.score(d["code_test"].astype(np.float64), b["z_own"].astype(np.float64), names, raw)
            t1 = s["T1"]
            top = sorted(t1["weakest_weights"].items(), key=lambda kv: -abs(kv[1]))[:3]
            curves = f"  curves {s['curves']}" if raw is not None else ""
            print(f"  {total:6d}  {'holds' if r['holds'] else 'fails'}  last {r['last'][0]:+.2f}/{r['last'][1]:+.2f}  "
                  f"worst {r['worst'][0]:+.2f}/{r['worst'][1]:+.2f}  rho1 {r['rho1']:.2f} | "
                  + " ".join(f"{n[:4]} {t1['own_r2'][n]:.2f}" for n in names) + " | "
                  + " ".join(f"{n[:4]} {v:+.2f}" for n, v in top) + curves, flush=True)
            series[seed].append((total, bool(r["holds"]), tuple(r["last"])))
        print()
    verdicts = rules(series) if stage == "86" else rules_86b(series, cfg["start"])
    complete = all(len([t for t, _, _ in series.get(s, []) if t > cfg["start"]]) == 6 for s in cfg["seeds"])
    for seed, v in sorted(verdicts.items()):
        print(f"seed {seed}: {v}")
    if stage == "86":
        reading = {"repaired": "both stage 64 failures were slow learning", "stable trade":
                   "at least one matched-width failure is not slow learning"}.get(verdicts.get(4), "unresolved")
    else:
        reading = {"repaired": "seed 4's failure was slow learning, repaired by nine times the recipe",
                   "still creeping": "slow learning, not repaired by nine times the recipe",
                   "stalled": "the slow repair stops short of holding"}[verdicts[4]]
    print(f"STAGE {stage}: {reading}" + ("" if complete else " (incomplete: fewer than 6 checkpoints per seed)"))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="what", required=True)
    pts = sub.add_parser("points")
    pts.add_argument("runs", nargs="+", type=Path)
    pts.add_argument("--stage", choices=sorted(STAGES), default="86")
    s = sub.add_parser("summary")
    s.add_argument("detect_json", type=Path)
    s.add_argument("--stage", choices=sorted(STAGES), default="86")
    a = p.parse_args()
    cfg = STAGES[a.stage]
    if a.what == "points":
        print(" ".join(points(a.runs, at=cfg["at"], starts=cfg["starts"], start=cfg["start"])))
    else:
        summary(a.detect_json, a.stage)


if __name__ == "__main__":
    main()

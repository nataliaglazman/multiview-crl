"""Stage 93 (rules in HANDOFF.md section 6, written before the runs): seed 4's 180,000-step model continued 20,000
steps at learning rates 1e-4 (the control), 3e-4 and 1e-3. continue_check.py's checkpoint pseudo-runs, keyed by rate.

    python causal/stage93/lr_check.py points RUN...        # pseudo-runs in causal/stage93/at/; prints LABEL=PATH pairs
    python causal/stage93/lr_check.py summary DETECT.json  # each arm's checkpoints, own parts and the rules
"""

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = HERE.parent.parent
sys.path.insert(0, str(D))
AT = HERE / "at"
START = 180_000
P86B = "ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1_c8_20k_plus40k_plus60k_plus60k_a100_s4"
START_RUN = D / "causal" / "stage86b" / "at" / f"{P86B}_at{START}"  # stage 86b's scored 180,000-step point, bundled
CONTROL, ARMS = "1e-4", ("3e-4", "1e-3")
FASTER, FLAT, COST, HOLD = 0.05, 0.02, 0.05, 0.40
LEVEL_AT = (START + 15_000, START + 20_000)


def rate_of(run_name):
    return re.search(r"_lr([0-9.e-]+)_a100_s4$", run_name).group(1)


def points(runs):
    """One folder per kept checkpoint (report.json copied, model.pt a link), named RUN_atTOTAL; returns LABEL=PATH
    pairs, the shared 180,000-step start first."""
    AT.mkdir(parents=True, exist_ok=True)
    pairs = [f"start_at{START}={START_RUN}"]
    for run in map(Path, runs):
        lr = rate_of(run.name)
        for checkpoint in sorted(run.glob("model_*.pt"), key=lambda c: int(c.stem.split("_")[1])):
            step = int(checkpoint.stem.split("_")[1])
            if step == 0:
                continue
            total = START + step
            folder = AT / f"{run.name}_at{total}"
            folder.mkdir(exist_ok=True)
            shutil.copyfile(run / "report.json", folder / "report.json")
            link = folder / "model.pt"
            if link.is_symlink() or link.exists():
                link.unlink()
            link.symlink_to(checkpoint.resolve())
            pairs.append(f"lr{lr}_at{total}={folder}")
    return pairs


def verdict(rows, own):
    """rows: lr -> {total: (holds, last, worst)}; own: lr -> {total: own R2 per view and factor}; plus the start."""
    level = {lr: [np.mean([rows[lr][t][1][v] for t in LEVEL_AT]) for v in (0, 1)] for lr in (CONTROL, *ARMS)}
    out = {"level": level}
    start_own, end = own["start"][START], START + 20_000
    for lr in ARMS:
        gap = [level[lr][v] - level[CONTROL][v] for v in (0, 1)]
        drops = {(view, f): start_own[view][f] - own[lr][end][view][f] for view in start_own for f in start_own[view]}
        out[lr] = {
            "gap": gap,
            "faster": all(g >= FASTER for g in gap),
            "above_flat": all(g >= FLAT for g in gap),
            "repaired": all(rows[lr][t][0] for t in LEVEL_AT),
            "cost": max(drops.values()) > COST or min(rows[lr][end][2]) < HOLD,
            "largest_drop": max(drops.items(), key=lambda kv: kv[1]),
        }
    out["control_repaired"] = all(rows[CONTROL][t][0] for t in LEVEL_AT)
    if any(out[lr]["faster"] and not out[lr]["cost"] for lr in ARMS):
        out["verdict"] = "a higher learning rate speeds the repair"
    elif any(out[lr]["faster"] for lr in ARMS):
        out["verdict"] = "a higher learning rate speeds the repair, at a cost"
    elif not any(out[lr]["above_flat"] for lr in ARMS):
        out["verdict"] = "a higher learning rate does not speed the repair"
    else:
        out["verdict"] = "unresolved"
    return out


def summary(detect_json):
    import pool_check  # torch and the bank only here

    table = json.loads(Path(detect_json).read_text())["rows"]
    rows, own = {}, {}
    for label, r in table.items():
        arm, total = re.fullmatch(r"(start|lr[0-9.e-]+)_at(\d+)", label).groups()
        arm, total = arm.removeprefix("lr"), int(total)
        d = np.load(pool_check.POOL / f"{r['run']}.npz")
        b = np.load(pool_check.CAUSAL / f"{r['run']}.npz")
        names = json.loads(str(b["meta"]))["content_factor_names"]
        raw = b["z_content"].astype(np.float64) if total in (START, START + 20_000) else None
        s = pool_check.score(d["code_test"].astype(np.float64), b["z_own"].astype(np.float64), names, raw)
        rows.setdefault(arm, {})[total] = (bool(r["holds"]), tuple(r["last"]), tuple(r["worst"]), r["rho1"],
                                            s.get("curves"))
        own.setdefault(arm, {})[total] = {v: s[v]["own_r2"] for v in ("T1", "FLAIR")}
    print("step, holds, last T1/FLAIR, ventricle-burden worst T1/FLAIR, rho1 | T1 own parts")
    for arm in ("start", CONTROL, *ARMS):
        print(f"{'start' if arm == 'start' else 'lr ' + arm}:")
        for total, (h, last, worst, rho1, curves) in sorted(rows[arm].items()):
            t1 = own[arm][total]["T1"]
            print(f"  {total:6d}  {'holds' if h else 'fails'}  last {last[0]:+.2f}/{last[1]:+.2f}  worst {worst[0]:+.2f}/"
                  f"{worst[1]:+.2f}  rho1 {rho1:.2f} | " + " ".join(f"{n[:4]} {v:.2f}" for n, v in t1.items())
                  + (f"  curves {curves}" if curves is not None else ""))
    for arm in (CONTROL, *ARMS):
        rows[arm][START] = rows["start"][START]
    out = verdict({a: {t: x[:3] for t, x in rows[a].items()} for a in (CONTROL, *ARMS)}, own)
    lv, s0 = out["level"], rows["start"][START][1]
    print(f"\nlevel (last value averaged over 195,000 and 200,000), T1 / FLAIR; the start {s0[0]:.3f} / {s0[1]:.3f}")
    print(f"  control 1e-4: {lv[CONTROL][0]:.3f} / {lv[CONTROL][1]:.3f}"
          f"{', repaired' if out['control_repaired'] else ''}")
    for lr in ARMS:
        o = out[lr]
        (view, factor), drop = o["largest_drop"]
        print(f"  lr {lr}: {lv[lr][0]:.3f} / {lv[lr][1]:.3f}, {o['gap'][0]:+.3f} / {o['gap'][1]:+.3f} against the "
              f"control: {'faster' if o['faster'] else 'not faster'}{', repaired' if o['repaired'] else ''}; "
              f"{'costs' if o['cost'] else 'no cost'} (largest own-part drop {drop:+.3f}, {factor} {view})")
    complete = all(len([t for t in rows[a] if t > START]) == 4 for a in (CONTROL, *ARMS))
    print(f"STAGE 93: {out['verdict']}" + ("" if complete else " (incomplete: fewer than 4 checkpoints per arm)"))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="what", required=True)
    pts = sub.add_parser("points")
    pts.add_argument("runs", nargs="+", type=Path)
    s = sub.add_parser("summary")
    s.add_argument("detect_json", type=Path)
    a = p.parse_args()
    if a.what == "points":
        print(" ".join(points(a.runs)))
    else:
        summary(a.detect_json)


if __name__ == "__main__":
    main()

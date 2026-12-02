"""Stage 103 (rules in HANDOFF.md section 6, written before the run): seed 4 continued from stage 93's control arm
(200,000 steps at 1e-4) to 400,000. The hold rule at 250,000, 300,000, 350,000 and 400,000, against the 200,000-step
start, read by one pool_check.py detect call. Scored by the paper-outline session at the user's request.

    python causal/stage103/s103.py points RUN          # pseudo-runs in causal/stage103/at/; prints LABEL=PATH pairs
    python causal/stage103/s103.py summary DETECT.json  # the checkpoints, own parts and the rules
"""

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
D = HERE.parent.parent
sys.path.insert(0, str(D))
AT = HERE / "at"
START = 200_000
SCORED = (250_000, 300_000, 350_000, 400_000)
P93 = (
    "ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1_c8_20k_plus40k_plus60k_plus60k"
    "_plus20k_lr1e-4_a100_s4"
)
START_RUN = D / "causal" / "stage93" / "at" / f"{P93}_at{START}"  # stage 93's control at 200,000, bundled there
PLATEAU = 0.05  # the last value at 400,000 within this of the start's, in both views


def checkpoint_at(run, step):
    found = [c for c in Path(run).glob("model_*.pt") if int(c.stem.split("_")[1]) == step]
    if len(found) != 1:
        raise SystemExit(f"{run}: no single checkpoint at step {step}")
    return found[0]


def points(run, totals=SCORED):
    """One folder per scored checkpoint (report.json copied, model.pt a link), named RUN_atTOTAL; returns LABEL=PATH
    pairs, the 200,000-step start first."""
    run = Path(run)
    AT.mkdir(parents=True, exist_ok=True)
    pairs = [f"start_at{START}={START_RUN}"]
    for total in totals:
        checkpoint = checkpoint_at(run, total - START)
        folder = AT / f"{run.name}_at{total}"
        folder.mkdir(exist_ok=True)
        shutil.copyfile(run / "report.json", folder / "report.json")
        link = folder / "model.pt"
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(checkpoint.resolve())
        pairs.append(f"at{total}={folder}")
    return pairs


def verdict(rows):
    """rows: total -> (holds, last (T1, FLAIR)), with the start at START and every total in SCORED."""
    two_in_a_row = [f"{a // 1000}k and {b // 1000}k" for a, b in zip(SCORED, SCORED[1:]) if rows[a][0] and rows[b][0]]
    start, end = rows[START][1], rows[SCORED[-1]][1]
    change = [end[v] - start[v] for v in (0, 1)]
    rate = [c / ((SCORED[-1] - START) / 10_000) for c in change]
    if two_in_a_row:
        name = "repairs"
    elif all(abs(c) <= PLATEAU for c in change):
        name = "plateau, does not repair"
    else:
        name = "unresolved (still creeping)" if min(change) > 0 else "unresolved"
    return {"verdict": name, "holds_twice": two_in_a_row, "change": change, "rate_per_10k": rate}


def summary(detect_json):
    import numpy as np

    import pool_check  # torch and the bank only here

    table = json.loads(Path(detect_json).read_text())["rows"]
    rows, lines = {}, []
    lines.append("step, holds, last T1/FLAIR, ventricle-burden worst T1/FLAIR, rho1 | T1 own parts")
    for label, r in sorted(table.items(), key=lambda kv: int(re.search(r"at(\d+)$", kv[0]).group(1))):
        total = int(re.search(r"at(\d+)$", label).group(1))
        d = np.load(pool_check.POOL / f"{r['run']}.npz")
        b = np.load(pool_check.CAUSAL / f"{r['run']}.npz")
        names = json.loads(str(b["meta"]))["content_factor_names"]
        s = pool_check.score(d["code_test"].astype(np.float64), b["z_own"].astype(np.float64), names, None)
        rows[total] = (bool(r["holds"]), tuple(r["last"]))
        t1 = s["T1"]["own_r2"]
        lines.append(
            f"  {total:6d}  {'holds' if r['holds'] else 'fails'}  last {r['last'][0]:+.2f}/{r['last'][1]:+.2f}  worst "
            f"{r['worst'][0]:+.2f}/{r['worst'][1]:+.2f}  rho1 {r['rho1']:.2f} | "
            + " ".join(f"{n[:4]} {v:.2f}" for n, v in t1.items())
        )
    if any(t not in rows for t in (START, *SCORED)):
        lines.append(f"STAGE 103: incomplete (scored {sorted(rows)})")
        return None, "\n".join(lines) + "\n"
    out = verdict(rows)
    c, r = out["change"], out["rate_per_10k"]
    lines.append(
        f"\nlast value 200,000 -> 400,000: {rows[START][1][0]:.3f} / {rows[START][1][1]:.3f} -> "
        f"{rows[SCORED[-1]][1][0]:.3f} / {rows[SCORED[-1]][1][1]:.3f} ({c[0]:+.3f} / {c[1]:+.3f}; per 10,000 steps "
        f"{r[0]:+.4f} / {r[1]:+.4f}); holds at two consecutive scored checkpoints: "
        + (", ".join(out["holds_twice"]) if out["holds_twice"] else "never")
    )
    lines.append(f"STAGE 103: {out['verdict']}")
    return out, "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="what", required=True)
    pts = sub.add_parser("points")
    pts.add_argument("run", type=Path)
    s = sub.add_parser("summary")
    s.add_argument("detect_json", type=Path)
    a = p.parse_args()
    if a.what == "points":
        print(" ".join(points(a.run)))
    else:
        print(summary(a.detect_json)[1], end="")


if __name__ == "__main__":
    main()

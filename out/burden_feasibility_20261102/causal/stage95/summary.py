"""Stage 95's check and reading (rules in HANDOFF.md section 6, written before any new result). No training.

    python causal/stage95/summary.py check-charts NEW.json STAGE85.json   # the re-charted codes repeat stage 85
    python causal/stage95/summary.py summary TABULAR.json TABULAR_RBF.json

Arms are NAME / T1 and NAME / FLAIR, with NAME p10_sN (10-unit parent), c8_sN (its 8-unit chart) or m8_sN (an 8-unit
code trained directly). Hold verdicts are the recorded ones (stored gauge): P10 from stages 76 and 85, M8 from stages
64/78 (PC) and 76 B (A100).
"""

import json
import sys

import numpy as np

VIEWS = ("T1", "FLAIR")
P10_SEEDS = (42, 2, 3, 4, 5, 36, 37, 38, 39, 40)
P10_FAILS = {4}
M8_HOLDS = (2, 3, 5, 6, 10, 11, 12, 13)
M8_FAILS = (42, 4, 7, 8, 9, 14, 15)


def check_charts(new_path, old_path, tol=0.02):
    new, old = json.load(open(new_path)), json.load(open(old_path))
    ok = True
    for label, row in sorted(new.items()):
        seed = label.rsplit("_s", 1)[1]
        ref = old[f"u8_c10_acb_s{seed}"]["chart"]
        mine = row["chart"]
        gaps = [abs(mine["own_r2"][v][f] - ref["own_r2"][v][f]) for v in VIEWS for f in ref["own_r2"][v]]
        same = mine["holds"] == ref["holds"] and max(gaps) <= tol
        ok &= same
        print(f"{label}: {'holds' if mine['holds'] else 'fails'} (stage 85: {'holds' if ref['holds'] else 'fails'}), "
              f"largest own-part gap {max(gaps):.3f}: {'repeats' if same else 'DIFFERS'}")
    print("check:", "passes" if ok else "FAILS, stop")
    return 0 if ok else 1


def summary(linear_path, rbf_path):
    lin, rbf = json.load(open(linear_path))["summary"], json.load(open(rbf_path))["summary"]

    def get(table, name, view, key):
        return table[f"{name} / {view}"][key]

    def mean(table, names, view, key):
        return float(np.mean([get(table, n, view, key) for n in names]))

    def sd(table, names, view, key):
        return float(np.std([get(table, n, view, key) for n in names], ddof=1)) if len(names) > 1 else 0.0

    hold_parents = [s for s in P10_SEEDS if s not in P10_FAILS]
    groups = {
        "P10, 10-unit parents that hold (9)": [f"p10_s{s}" for s in hold_parents],
        "C8, their 8-unit charts (9)": [f"c8_s{s}" for s in hold_parents],
        "M8, 8 units trained directly, holders (8)": [f"m8_s{s}" for s in M8_HOLDS],
        "M8, 8 units trained directly, failures (7)": [f"m8_s{s}" for s in M8_FAILS],
        "P10 s4, the failing parent": ["p10_s4"],
        "C8 s4, its chart": ["c8_s4"],
    }
    print("Means (SD), T1 / FLAIR. Bias: the mean estimate minus the true effect of 1 (tabular covariates alone .60).")
    print(f"{'group':44s} {'bias, rbf':>21s} {'bias, linear':>21s} {'image-tabular F1':>21s} {'PC F1':>13s}")
    for title, names in groups.items():
        cells = []
        for table, key in ((rbf, "bias"), (lin, "bias"), (lin, "image_tabular_f1")):
            cells.append(" / ".join(f"{mean(table, names, v, key):.3f}" for v in VIEWS)
                         + (" (" + "/".join(f"{sd(table, names, v, key):.2f}" for v in VIEWS) + ")" if len(names) > 1
                            else ""))
        pc = " / ".join(f"{mean(lin, names, v, 'skeleton_f1'):.3f}" for v in VIEWS)
        print(f"{title:44s} {cells[0]:>21s} {cells[1]:>21s} {cells[2]:>21s} {pc:>13s}")
    for row in ("tabular", "oracle factors"):
        print(f"{row:44s} {rbf[row]['bias']:>21.3f} {lin[row]['bias']:>21.3f}")

    print("\nR1, each chart against its holding parent (rbf bias within .02, image-tabular F1 within .05, both views):")
    passes = 0
    for s in hold_parents:
        db = [get(rbf, f"c8_s{s}", v, "bias") - get(rbf, f"p10_s{s}", v, "bias") for v in VIEWS]
        df = [get(lin, f"c8_s{s}", v, "image_tabular_f1") - get(lin, f"p10_s{s}", v, "image_tabular_f1") for v in VIEWS]
        ok = all(abs(x) <= 0.02 for x in db) and all(abs(x) <= 0.05 for x in df)
        passes += ok
        print(f"  s{s}: bias {db[0]:+.3f} / {db[1]:+.3f}, F1 {df[0]:+.3f} / {df[1]:+.3f}: {'keeps' if ok else 'moves'}")
    r1 = "works" if passes >= 8 else "fails" if passes <= 6 else "unresolved"
    print(f"R1: {passes} of {len(hold_parents)} keep their parent's estimates: {r1}")

    holders, failures = groups["M8, 8 units trained directly, holders (8)"], groups["M8, 8 units trained directly, failures (7)"]
    charts = groups["C8, their 8-unit charts (9)"]
    gb = [mean(rbf, failures, v, "bias") - mean(rbf, holders, v, "bias") for v in VIEWS]
    gf = [mean(lin, holders, v, "image_tabular_f1") - mean(lin, failures, v, "image_tabular_f1") for v in VIEWS]
    if all(b >= 0.02 or f >= 0.04 for b, f in zip(gb, gf)):
        r2 = "supported"
    elif all(b < 0.01 and f < 0.02 for b, f in zip(gb, gf)):
        r2 = "not supported"
    else:
        r2 = "unresolved"
    print(f"\nR2: failures' bias above holders' by {gb[0]:+.3f} / {gb[1]:+.3f}; holders' F1 above failures' by "
          f"{gf[0]:+.3f} / {gf[1]:+.3f}: {r2}")

    cb = [mean(rbf, charts, v, "bias") for v in VIEWS]
    hb = [mean(rbf, holders, v, "bias") for v in VIEWS]
    fb = [mean(rbf, failures, v, "bias") for v in VIEWS]
    if all(c <= h + 0.01 and c <= f - 0.02 for c, h, f in zip(cb, hb, fb)):
        r3 = "works"
    elif any(c >= f for c, f in zip(cb, fb)):
        r3 = "fails"
    else:
        r3 = "unresolved"
    print(f"R3: charts' mean bias {cb[0]:.3f} / {cb[1]:.3f} against holders' {hb[0]:.3f} / {hb[1]:.3f} and failures' "
          f"{fb[0]:.3f} / {fb[1]:.3f}: {r3}")
    return 0


if __name__ == "__main__":
    if sys.argv[1] == "check-charts":
        sys.exit(check_charts(sys.argv[2], sys.argv[3]))
    sys.exit(summary(sys.argv[2], sys.argv[3]))

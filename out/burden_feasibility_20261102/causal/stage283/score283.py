"""Stage 283's scoring on the PC (rules in causal/stage283/NOTES.md, written before any bank was built).

    python causal/stage283/score283.py bundle            a bundle per finished run, on its bank's 1,000 test subjects
    python causal/stage283/score283.py read [--workers 6]  stage 96's kernel readout through stage 278's tally.py for
                                                          every bundle (scores.json), then rules R1-R3 (read.txt)

Run from the repository root. Only banks that passed their gates (gates.json) are read, L with the class gate K2
measured (below, or equal after a raised gain). A run counts only when its log ends with DONE (gate G1); a missing
run is named.
"""

import argparse
import json
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

S = Path(__file__).resolve().parent
D = S.parents[1]
ROOT = D.parents[1]
sys.path.insert(0, str(D / "causal" / "stage278"))

BANKS = ("h", "l")
MATCHED, WIDER = 9, 11
ARMS = [(letter, units) for letter in BANKS for units in (MATCHED, WIDER)]
SEEDS = tuple(range(6, 16))
SPOT, SHARED, BURDEN = "the spot is the part lost", "the loss is shared", "burden is the part lost"
MIXED, HELD = "mixed", "held at the matched width"
WEAKER = "the weaker local feature is the one lost"
STAYS = "the loss stays with burden"
STRONGER = "the spot is lost even when it is the stronger"
UNDECIDED = "not decided"


def run_name(letter, units, seed):
    return (f"ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_s283{letter}_abl_codebatch_predict1"
            f"_c{units}_20k_a100_s{seed}")


def arm_of(label):
    return label.rsplit("_s", 1)[0]  # 'h_c9_s6' -> 'h_c9'


def finished(name):
    log = D / "logs" / f"{name}.log"
    return log.exists() and log.read_bytes().replace(b"\0", b"").strip().endswith(b"DONE")


def bundle():
    made = 0
    for letter, units in ARMS:
        for seed in SEEDS:
            name = run_name(letter, units, seed)
            out = D / "causal" / f"{name}.npz"
            if not finished(name) or out.exists():
                continue
            log = S / "logs" / f"bundle_{letter}_c{units}_s{seed}.log"
            log.parent.mkdir(exist_ok=True)
            with open(log, "w") as handle:
                subprocess.run([sys.executable, str(S / "bundle283.py"), str(D / "runs" / name), str(out)],
                               cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT, check=True)
            made += 1
            print(f"bundle {letter} c{units} s{seed}", flush=True)
    print(f"{made} bundles made")


def mean_shares(row):
    return np.mean([row[v]["lost_shares"] for v in ("T1", "FLAIR")], axis=0)


def mean_r2(row):
    return np.mean([row[v]["r2"] for v in ("T1", "FLAIR")], axis=0)


def r1(rows, names):
    """Rule R1 on one bank's matched-width codes: where the lost direction of the incomplete ones lies."""
    incomplete = [row for row in rows if not row["complete"]]
    if len(incomplete) < 2:
        return {"word": HELD, "incomplete": len(incomplete)}
    shares = np.mean([mean_shares(row) for row in incomplete], axis=0)
    spot, burden = float(shares[names.index("spot")]), float(shares[names.index("burden")])
    if spot >= 0.50:
        word = SPOT
    elif spot >= 0.25:
        word = SHARED
    else:
        word = BURDEN if burden >= 0.50 else MIXED
    return {"word": word, "incomplete": len(incomplete), "share": spot, "burden_share": burden,
            "mean_shares": dict(zip(names, (float(v) for v in shares)))}


def r2(readings, classes):
    """Rule R2, the stage's reading, from R1's word for H and for L. ``classes``: the banks that passed their gates
    with the class gate K2 measured."""
    if "h" not in classes or "l" not in classes:
        return "not read: " + " and ".join(b.upper() for b in BANKS if b not in classes) + " did not pass the gates"
    if "h" not in readings or "l" not in readings:
        return "not read: a bank has no matched-width codes yet"
    high, low = readings["h"]["word"], readings["l"]["word"]
    equal = classes["l"] == "equal"
    if high == BURDEN and (low == SPOT or (equal and low == SHARED)):
        return WEAKER + (" (at equal image effect)" if equal else "")
    if low == BURDEN:
        return STAYS
    if high == SPOT:
        return STRONGER
    return UNDECIDED


def r3(counts):
    """Rule R3: counts maps each bank to (complete at 9 units, n, complete at 11 units, n)."""
    from scipy.stats import fisher_exact

    out = {"banks": {}, "word": "not read: no bank has both widths"}
    for letter, (c9, n9, c11, n11) in counts.items():
        out["banks"][letter] = {"matched": [c9, n9], "wider": [c11, n11], "lost_at_either_width": c11 <= 0.2 * n11}
    if counts:
        c9, n9, c11, n11 = (sum(v[i] for v in counts.values()) for i in range(4))
        p = float(fisher_exact([[c9, n9 - c9], [c11, n11 - c11]], alternative="less").pvalue)
        out.update(pooled=[c9, n9, c11, n11], p=p,
                   word="the wider code is complete more often, as on the main bank" if p < 0.05 else "no width effect shown")
    return out


def verdicts(rows, names, classes):
    """rows: label 'h_c9_s6' -> tally row; classes: bank letter -> the class gate K2 measured, for the banks that
    passed their gates. Returns every rule's reading and the described numbers."""
    arms = {}
    for label, row in rows.items():
        arms.setdefault(arm_of(label), []).append(row)
    out = {"arms": {}, "R1": {}, "missing": [f"{l}_c{u}" for l, u in ARMS if l in classes
                                             and len(arms.get(f"{l}_c{u}", [])) < len(SEEDS)]}
    for arm, group in arms.items():
        r2s = np.array([mean_r2(row) for row in group])
        out["arms"][arm] = {"n": len(group), "complete": int(sum(row["complete"] for row in group)),
                            "mean_r2": dict(zip(names, (float(v) for v in r2s.mean(0))))}
    counts = {}
    for letter in classes:
        matched, wider = f"{letter}_c{MATCHED}", f"{letter}_c{WIDER}"
        if matched not in arms:
            continue
        out["R1"][letter] = r1(arms[matched], names)
        wide = [row for row in arms.get(wider, []) if row["complete"]]
        if wide:
            reference = np.mean([mean_r2(row) for row in wide], axis=0)
            deficit = reference - np.mean([mean_r2(row) for row in arms[matched]], axis=0)
            out["arms"][matched]["mean_deficit"] = dict(zip(names, (float(v) for v in deficit)))
        if wider in arms:
            a, b = out["arms"][matched], out["arms"][wider]
            counts[letter] = (a["complete"], a["n"], b["complete"], b["n"])
    out["R2"] = r2(out["R1"], classes)
    out["R3"] = r3(counts)
    return out


def show(report, rows, names, classes):
    short = [n[:5] for n in names]
    lines = ["Stage 283 (kernel readout, each bank's 1,000 test subjects; shares and R2 are the mean of the two views)", ""]
    for arm, cell in sorted(report["arms"].items()):
        letter, units = arm.split("_c")
        lines.append(f"== bank {letter.upper()}, {units} units: {cell['complete']} of {cell['n']} complete")
        lines.append("   mean R2      " + " ".join(f"{s} {cell['mean_r2'][n]:.2f}" for s, n in zip(short, names)))
        if "mean_deficit" in cell:
            lines.append("   mean deficit " + " ".join(f"{s} {cell['mean_deficit'][n]:+.2f}" for s, n in zip(short, names)))
        for label, row in sorted(rows.items(), key=lambda kv: int(kv[0].rsplit("_s", 1)[1])):
            if arm_of(label) == arm and not row["complete"]:
                lines.append(f"   {label:10s} incomplete; lost direction: "
                             + " ".join(f"{s} {v:.2f}" for s, v in zip(short, mean_shares(row))))
    lines.append("")
    for letter, cell in report["R1"].items():
        extra = "" if "share" not in cell else (f" (the spot's mean share {cell['share']:.2f}, burden's "
                                                f"{cell['burden_share']:.2f}, {cell['incomplete']} incomplete codes)")
        lines.append(f"R1, bank {letter.upper()} (spot {classes[letter]} burden): {cell['word']}{extra}")
    lines.append(f"R2: {report['R2']}")
    cell = report["R3"]
    lines.append(f"R3: {cell['word']}" + (f" (pooled {cell['pooled'][0]} of {cell['pooled'][1]} at {MATCHED} units "
                                          f"against {cell['pooled'][2]} of {cell['pooled'][3]} at {WIDER}; "
                                          f"p = {cell['p']:.4f})" if "pooled" in cell else ""))
    for letter, bank in cell["banks"].items():
        if bank["lost_at_either_width"]:
            lines.append(f"    bank {letter.upper()}: lost at either width ({bank['wider'][0]} of {bank['wider'][1]} "
                         f"at {WIDER} units)")
    if report["missing"]:
        lines.append("NOT COMPLETE, arms with fewer than ten runs: " + ", ".join(report["missing"]))
    return "\n".join(lines)


def read(workers):
    import tally as T

    gates = json.loads((S / "gates.json").read_text())
    classes = {name: cell["class"] for name, cell in gates.items() if cell["passes"] and name in BANKS}
    jobs, unfinished = [], []
    for letter, units in ARMS:
        if letter not in classes:
            continue
        for seed in SEEDS:
            name = run_name(letter, units, seed)
            path = D / "causal" / f"{name}.npz"
            if finished(name) and path.exists():
                jobs.append((f"{letter}_c{units}_s{seed}", f"{letter}_c{units}", str(path.relative_to(ROOT))))
            else:
                unfinished.append(f"{letter}_c{units}_s{seed}")
    if not jobs:
        raise SystemExit("no finished run with a bundle yet")
    with ProcessPoolExecutor(workers) as pool:
        rows = dict(pool.map(T.one, jobs))
    names = next(iter(rows.values()))["names"]
    if names[3] != "spot" or len(names) != 8:
        raise SystemExit(f"the bundles' factors are {names}: not this stage's eight")
    report = verdicts(rows, names, classes)
    report["unfinished"] = unfinished
    (S / "scores.json").write_text(json.dumps({"rows": rows, "report": report, "classes": classes}, indent=1) + "\n")
    text = show(report, rows, names, classes)
    if unfinished:
        text += "\nruns not finished or without a bundle (gate G1): " + ", ".join(unfinished)
    (S / "read.txt").write_text(text + "\n")
    print(text)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=("bundle", "read"))
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    bundle() if a.step == "bundle" else read(a.workers)


if __name__ == "__main__":
    main()

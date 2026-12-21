"""Stage 279's scoring on the PC (rules in causal/stage279/NOTES.md, amendment A1, written before any bank was built).

    python causal/stage279/score279.py bundle            a bundle per finished run, on its bank's 1,000 test subjects
    python causal/stage279/score279.py read [--workers 6]  stage 96's kernel readout through stage 278's tally.py for
                                                          every bundle (scores.json), then rules R1-R4 (read.txt)

Run from the repository root. Only banks that passed their gates (gates.json) are read, each with the class gate B2
measured (below or equal). A run counts only when its log ends with DONE (gate G1); a missing run is named.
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

DESIGNATED = {"s1": "sulcal", "s2": "sulcal", "t": "temporal", "v": "ventricle"}
ARMS = [(letter, units) for letter in DESIGNATED for units in (8, 10)] + [("m", 8)]  # m: the main bank on CREATE (A2)
SEEDS = tuple(range(6, 16))
MOVED, SHARED, STAYED = "the loss moved to it", "the loss is shared", "the loss stayed with burden"
MIXED, HELD = "mixed", "held at the matched width"
PREDICTED = {"below": (MOVED,), "equal": (MOVED, SHARED)}
RISE = 0.15  # R3 (A2): how much sulcal's share must exceed the main bank's on the same cluster


def run_name(letter, units, seed):
    return (f"ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_s279{letter}_abl_codebatch_predict1"
            f"_c{units}_20k_a100_s{seed}")


def arm_of(label):
    return label.rsplit("_s", 1)[0]  # 's1_c8_s6' -> 's1_c8'


def finished(name):
    log = D / "logs" / f"{name}.log"
    return log.exists() and log.read_bytes().replace(b"\0", b"").strip().endswith(b"DONE")


def bundle():
    made = 0
    for letter, units in ARMS:
        for seed in SEEDS:
            name = run_name(letter, units, seed)
            out = D / "causal" / f"{name}.npz"
            if not finished(name):
                continue
            if out.exists():
                continue
            log = S / "logs" / f"bundle_{letter}_c{units}_s{seed}.log"
            log.parent.mkdir(exist_ok=True)
            with open(log, "w") as handle:
                subprocess.run([sys.executable, str(D / "causal_bundle.py"), str(D / "runs" / name), str(out)],
                               cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT, check=True)
            made += 1
            print(f"bundle {letter} c{units} s{seed}", flush=True)
    print(f"{made} bundles made")


def mean_shares(row):
    return np.mean([row[v]["lost_shares"] for v in ("T1", "FLAIR")], axis=0)


def mean_r2(row):
    return np.mean([row[v]["r2"] for v in ("T1", "FLAIR")], axis=0)


def r1(rows, part, names, kind):
    """Rule R1 on one bank's 8-unit codes: where the lost direction of the incomplete ones lies. ``kind`` is the
    bank's class from gate B2 (below or equal), which says what the candidate rule predicts."""
    incomplete = [row for row in rows if not row["complete"]]
    if len(incomplete) < 2:
        return {"word": HELD, "incomplete": len(incomplete), "follows": False}
    shares = np.mean([mean_shares(row) for row in incomplete], axis=0)
    own, burden = float(shares[names.index(part)]), float(shares[names.index("burden")])
    if own >= 0.50:
        word = MOVED
    elif own >= 0.25:
        word = SHARED
    else:
        word = STAYED if burden >= 0.50 else MIXED
    return {"word": word, "incomplete": len(incomplete), "share": own, "burden_share": burden,
            "follows": word in PREDICTED[kind], "mean_shares": dict(zip(names, (float(v) for v in shares)))}


def r2(counts):
    """Rule R2: counts maps each bank that follows the rule to (complete at 8 units, n, complete at 10 units, n)."""
    from scipy.stats import fisher_exact

    out = {"banks": {}, "word": "not read: no bank follows the rule"}
    for letter, (c8, n8, c10, n10) in counts.items():
        out["banks"][letter] = {"c8": [c8, n8], "c10": [c10, n10], "lost_at_either_width": c10 <= 0.2 * n10}
    if counts:
        c8, n8, c10, n10 = (sum(v[i] for v in counts.values()) for i in range(4))
        p = float(fisher_exact([[c8, n8 - c8], [c10, n10 - c10]], alternative="less").pvalue)
        wider = p < 0.05
        out.update(pooled=[c8, n8, c10, n10], p=p,
                   word="the wider code is complete more often, as on the main bank" if wider else "no width effect shown")
    return out


def r3(main_rows, s1_rows, names):
    """Rule R3 (A2): sulcal's mean share of the lost direction in the incomplete 8-unit codes of the main bank on the
    same cluster (arm M) and of S1."""
    shares = []
    for rows in (main_rows, s1_rows):
        incomplete = [row for row in rows if not row["complete"]]
        if len(incomplete) < 2:
            return {"word": "not read: M or S1 has fewer than two incomplete codes or is missing", "shares": shares}
        shares.append(float(np.mean([mean_shares(row) for row in incomplete], axis=0)[names.index("sulcal")]))
    rose = shares[1] - shares[0] >= RISE
    return {"word": "the share rose with the lowered effect" if rose else "the share did not rise", "shares": shares}


def r4(readings):
    """Rule R4 from R1's readings of the banks that passed their gates."""
    if not readings:
        return "not read: no bank"
    follows = {letter for letter, cell in readings.items() if cell["follows"]}
    smooth, hard = {"s1", "s2"} & set(readings), {"t", "v"} & set(readings)
    if sum(cell["word"] == STAYED for cell in readings.values()) >= 2:
        return "the failure is about burden, not about image effect"
    if follows == set(readings) and smooth and hard:
        return "the part lost is the one with the smallest image effect, whatever the feature"
    if smooth and smooth <= follows and not (hard & follows):
        return "it holds for the smooth feature only"
    return "no general reading (see each bank)"


def verdicts(rows, names, classes):
    """rows: label 's1_c8_s6' -> tally row; classes: bank letter -> below or equal (gate B2). Returns every rule's
    reading and the described numbers."""
    arms = {}
    for label, row in rows.items():
        arms.setdefault(arm_of(label), []).append(row)
    out = {"arms": {}, "R1": {}, "missing": [f"{l}_c{u}" for l, u in ARMS if (l in classes or l == "m")
                                             and len(arms.get(f"{l}_c{u}", [])) < len(SEEDS)]}
    for arm, group in arms.items():
        r2s = np.array([mean_r2(row) for row in group])
        out["arms"][arm] = {"n": len(group), "complete": int(sum(row["complete"] for row in group)),
                            "mean_r2": dict(zip(names, (float(v) for v in r2s.mean(0))))}
    for letter in classes:
        if f"{letter}_c8" not in arms:
            continue
        out["R1"][letter] = r1(arms[f"{letter}_c8"], DESIGNATED[letter], names, classes[letter])
        wide = [row for row in arms.get(f"{letter}_c10", []) if row["complete"]]
        if wide:
            reference = np.mean([mean_r2(row) for row in wide], axis=0)
            deficit = reference - np.mean([mean_r2(row) for row in arms[f"{letter}_c8"]], axis=0)
            out["arms"][f"{letter}_c8"]["mean_deficit"] = dict(zip(names, (float(v) for v in deficit)))
    counts = {}
    for letter, cell in out["R1"].items():
        if cell["follows"] and f"{letter}_c10" in arms:
            a, b = out["arms"][f"{letter}_c8"], out["arms"][f"{letter}_c10"]
            counts[letter] = (a["complete"], a["n"], b["complete"], b["n"])
    out["R2"] = r2(counts)
    out["R3"] = r3(arms.get("m_c8", []), arms.get("s1_c8", []), names)
    out["R4"] = r4(out["R1"])
    return out


def show(report, rows, names, classes):
    short = [n[:5] for n in names]
    lines = ["Stage 279 (kernel readout, each bank's 1,000 test subjects; shares and R2 are the mean of the two views)", ""]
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
        extra = "" if "share" not in cell else (f" ({DESIGNATED[letter]}'s mean share {cell['share']:.2f}, burden's "
                                                f"{cell['burden_share']:.2f}, {cell['incomplete']} incomplete codes)")
        lines.append(f"R1, bank {letter.upper()} ({DESIGNATED[letter]}, {classes[letter]}): {cell['word']}{extra}; "
                     f"{'follows' if cell['follows'] else 'does NOT follow'} the rule")
    cell = report["R2"]
    lines.append(f"R2: {cell['word']}" + (f" (pooled {cell['pooled'][0]} of {cell['pooled'][1]} at 8 units against "
                                          f"{cell['pooled'][2]} of {cell['pooled'][3]} at 10; p = {cell['p']:.4f})"
                                          if "pooled" in cell else ""))
    for letter, bank in cell["banks"].items():
        if bank["lost_at_either_width"]:
            lines.append(f"    bank {letter.upper()}: lost at either width ({bank['c10'][0]} of {bank['c10'][1]} at 10 units)")
    lines.append(f"R3 (sulcal's share in M, then in S1): {report['R3']['word']} "
                 f"({', '.join(f'{v:.2f}' for v in report['R3']['shares'])})")
    lines.append(f"R4: {report['R4']}")
    if report["missing"]:
        lines.append("NOT COMPLETE, arms with fewer than ten runs: " + ", ".join(report["missing"]))
    return "\n".join(lines)


def read(workers):
    import tally as T

    gates = json.loads((S / "gates.json").read_text())
    classes = {letter: cell["class"] for letter, cell in gates.items() if cell["passes"]}
    jobs, unfinished = [], []
    for letter, units in ARMS:
        if letter not in classes and letter != "m":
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

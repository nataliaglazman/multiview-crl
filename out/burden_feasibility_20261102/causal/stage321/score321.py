"""Stage 321, step 3 (rules: NOTES.md): the reading, gates 3 to 5, the words and both rules. On the PC.

  python score321.py bundle              every finished run's codes of the main bank's 1,000 test people (causal_bundle.py)
  python score321.py read [--workers 6]  the paper's reader (stage 278's tally.py) on those codes and on stage 97's five
                                         -> scores.json, then the gates and rules -> read.txt

Run from the repo root with PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
"""

import argparse
import json
import re
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

S = Path(__file__).resolve().parent
D = S.parents[1]
ROOT = D.parents[1]
CELLS = {"S_r00": None, "F_r90": 0.9, "F_r60": 0.6, "F_r30": 0.3, "F_r00": 0.0}  # F's correlation between visits
SEEDS = (66, 67, 68, 69, 70)
NAMES = ["brain", "ventricle", "burden", "thickness", "temporal", "lr", "sulcal"]
CHANGED, LASTING = ["lr", "sulcal"], ["brain", "ventricle", "burden", "thickness", "temporal"]
HOLD, MOST_LOST, KEPT_IN, DROPPED_IN, STEPS = 0.40, 0.10, 4, 1, 20000
KEPT, FADING, DROPPED = "kept", "fading", "dropped"
PAPER = "ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1_c10_20k_a100_s{}"


def run_name(cell, seed):
    return f"ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_visits_{cell}_codebatch_predict1_c10_20k_a100_s{seed}"


# --- the rules -------------------------------------------------------------------------------------------------------


def word(far, same):
    """One factor at one size, from F's and S's reads over the seeds."""
    held = int((np.asarray(far) >= HOLD).sum())
    if held <= DROPPED_IN:
        return DROPPED
    if held >= KEPT_IN and np.mean(same) - np.mean(far) <= MOST_LOST:
        return KEPT
    return FADING


def rule_1(words):
    """factor -> its word at a correlation of 0."""
    gone = [f for f in CHANGED if words[f] == DROPPED]
    lost = [f"{f} {words[f]}" for f in LASTING if words[f] != KEPT]
    if len(gone) == 2:
        return "drops what changes, at a cost (" + ", ".join(lost) + ")" if lost else "drops what changes, keeps what lasts"
    if len(gone) == 1:
        rest = "all kept" if not lost else ", ".join(lost)
        return f"partly: only {gone[0]} is dropped (the five lasting factors: {rest})"
    return "no: neither changed factor is dropped"


def size_of(r):
    return f"{r:g} (a typical change of {np.sqrt(2 * (1 - r)):.2f} times the spread between people)"


def rule_2(words):
    """One changed factor's word at each correlation -> how large a change must be."""
    order = sorted(words, reverse=True)
    rank = [[KEPT, FADING, DROPPED].index(words[r]) for r in order]
    if any(a > b for a, b in zip(rank, rank[1:])):
        return "no size is quoted, the words are out of order: " + ", ".join(f"{r:g} {words[r]}" for r in order)
    gone, kept = ([r for r in order if words[r] == w] for w in (DROPPED, KEPT))
    return ("dropped from a correlation of " + size_of(max(gone)) + " down" if gone else "dropped at no size") + "; " + (
        "still kept at " + size_of(min(kept)) if kept else "kept at no size")


# --- the runs' logs --------------------------------------------------------------------------------------------------


def log_faults(cell, seed, text):
    """(what is wrong with a run's log, the GPU types it names) for gate 3."""
    text, faults = text.replace("\0", ""), []
    arm, size = cell.split("_")
    if not re.search(r"^DONE$", text, re.M):
        faults.append("not finished")
    if not re.search(rf"^step +{STEPS} ", text, re.M):
        faults.append(f"no line for step {STEPS}")
    if not re.search(rf"^arm {arm}, size {size}: .*gate 2 passes$", text, re.M):
        faults.append("no gate 2 line of its arm and size")
    if f"--seed {seed} " not in text + " ":
        faults.append("another seed")
    types = {"A100" if "A100" in g else g for g in re.findall(r" on \S+ \(([^)]+)\)", text)}  # whatever its memory
    return faults, types


def gate_3(logs):
    """logs: (cell, seed) -> text."""
    faults, types = [], {}
    for (cell, seed), text in logs.items():
        found, gpus = log_faults(cell, seed, text)
        faults += [f"{cell} s{seed}: {f}" for f in found]
        types.setdefault(seed, set()).update(gpus or {"unknown"})
    faults += [f"seed {s} ran on {', '.join(sorted(t))}" for s, t in types.items() if len(t) != 1 or "unknown" in t]
    return faults


# --- the reading -----------------------------------------------------------------------------------------------------


def lower(row):
    if row["names"] != NAMES:
        raise SystemExit(f"the codes' factors are {row['names']}")
    return np.minimum(row["T1"]["r2"], row["FLAIR"]["r2"])


def reading(rows, logs, stored):
    """(lines of read.txt, whether every gate passes). rows: label -> tally.py's row; stored: seed -> stage 278's row."""
    lines, faults = [], gate_3(logs)
    lines.append("Gate 3 (25 finished runs, one GPU type a seed): " + ("FAILS: " + "; ".join(faults) if faults else "passes"))
    ok = not faults
    missing = [f"{c} s{s}" for c in CELLS for s in SEEDS if f"{c}_s{s}" not in rows]
    if missing:
        return lines + ["NOT READ: no code for " + ", ".join(missing)], False
    gap = max(np.abs(np.subtract(rows[f"paper_s{s}"][v]["r2"], stored[s][v]["r2"])).max() for s in SEEDS for v in ("T1", "FLAIR"))
    lines.append(f"Gate 4 (stage 97's codes read as stored): largest difference {gap:.1e}, " + ("passes" if gap < 1e-6 else "FAILS"))
    ok &= bool(gap < 1e-6)
    r2 = {c: np.stack([lower(rows[f"{c}_s{s}"]) for s in SEEDS]) for c in (*CELLS, "paper")}  # seeds x factors
    whole = int((r2["S_r00"] >= HOLD).all(1).sum())
    lines.append(f"Gate 5 (S holds all seven factors in at least {KEPT_IN} of 5 seeds): {whole} of 5, "
                 + ("passes" if whole >= KEPT_IN else "FAILS"))
    ok &= whole >= KEPT_IN
    lines += ["", "Own-part R2, lower of T1 and FLAIR, mean over five seeds (seeds that hold it, of 5)",
              " " * 26 + "".join(f"{n:>13s}" for n in NAMES)]
    titles = {"paper": "stage 97, same seeds", "S_r00": "S, same visit"}
    for c in ("paper", *CELLS):
        cells = "".join(f"{m:9.2f} ({h})" for m, h in zip(r2[c].mean(0), (r2[c] >= HOLD).sum(0)))
        lines.append(f"{titles.get(c, f'F, correlation {CELLS.get(c)}'):26s}" + cells)
    if not ok:
        return lines + ["", "A gate fails: the rules are not read"], False
    words = {c: {n: word(r2[c][:, i], r2["S_r00"][:, i]) for i, n in enumerate(NAMES)} for c, r in CELLS.items() if r is not None}
    lines += ["", "Words (kept: held in at least 4 of 5 seeds and at most .10 below S; dropped: held in at most 1)",
              " " * 26 + "".join(f"{n:>13s}" for n in NAMES)]
    lines += [f"{f'F, correlation {CELLS[c]}':26s}" + "".join(f"{w[n]:>13s}" for n in NAMES) for c, w in words.items()]
    lines += ["", "Rule 1, at a correlation of 0: " + rule_1(words["F_r00"]), "Rule 2, how large must the change be?"]
    lines += [f"  {f}: " + rule_2({CELLS[c]: w[f] for c, w in words.items()}) for f in CHANGED]
    not_kept = [f"{f} {w[f]} at {CELLS[c]:g}" for c, w in words.items() for f in LASTING if w[f] != KEPT]
    lines.append("  lasting factors not kept at some size: " + (", ".join(not_kept) if not_kept else "none"))
    far = max((float((r2["S_r00"] - r2[c]).mean(0)[NAMES.index(f)]), f, CELLS[c]) for c in words for f in LASTING)
    lines += ["", f"Described: the most a lasting factor loses against S is {far[0]:.2f} ({far[1]}, correlation {far[2]:g}); S minus "
              "stage 97's codes of the same seeds: "
              + ", ".join(f"{n} {d:+.2f}" for n, d in zip(NAMES, (r2["S_r00"] - r2["paper"]).mean(0)))]
    return lines, True


def bundles():
    return {f"{c}_s{s}": S / "bundles" / f"{c}_s{s}.npz" for c in CELLS for s in SEEDS}


def bundle():
    for (cell, seed), out in zip(((c, s) for c in CELLS for s in SEEDS), bundles().values()):
        run = D / "runs" / run_name(cell, seed)
        if out.exists() or not (run / "model.pt").exists():
            continue
        done = subprocess.run([sys.executable, str(D / "causal_bundle.py"), str(run), str(out)], cwd=ROOT,
                              capture_output=True, text=True)
        print(done.stdout.strip()[-300:] if not done.returncode else done.stderr[-2000:], flush=True)
        if done.returncode:
            raise SystemExit(f"no bundle for {run.name}")


def read(workers):
    sys.path.insert(0, str(D / "causal" / "stage278"))
    import tally

    jobs = [(k, "s321", str(p)) for k, p in bundles().items() if p.exists()]
    jobs += [(f"paper_s{s}", "paper", str(D / "causal" / f"{PAPER.format(s)}.npz")) for s in SEEDS]
    with ProcessPoolExecutor(workers) as pool:
        rows = dict(pool.map(tally.one, jobs))
    (S / "scores.json").write_text(json.dumps(rows, indent=1) + "\n")
    logs = {(c, s): D / "logs" / f"{run_name(c, s)}.log" for c in CELLS for s in SEEDS}
    logs = {k: p.read_text(errors="replace") if p.exists() else "" for k, p in logs.items()}
    known = json.loads((D / "causal" / "stage278" / "tally.json").read_text())
    lines, ok = reading(rows, logs, {s: known[f"main10_s{s}"] for s in SEEDS})
    (S / "read.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0 if ok else 1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("bundle", "read"))
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    return bundle() if a.what == "bundle" else read(a.workers)


if __name__ == "__main__":
    sys.exit(main())

"""Stage 302's pilot read on the PC (rules in causal/stage302/NOTES.md, written 21 Dec 23:58 before anything was built).

    python causal/stage302/score302.py pilot LETTER [--workers 5]      (from the repository root; LETTER a or b)

The pilot of one rung: the whole-brain arm at 11 units, five codes, seeds 16-20. Each code's bundle
(causal/stage302/bundles/) is read with stage 278's tally.py (stage 96's kernel readout, per own part). A code
holds the spot when the spot's own part reads at .40 or more in both views. The rule (Procedure, step 2): at most
1 of 5 hold it -> the rung is the test bank; 2 or more -> the rung is too strong. Gates: the rung's bank gates and
gate S (gates/LETTER/gates.json), C (the trainer and each run's arguments), T (every log ends in DONE after step
20,000), G (stage 277's ten E10 codes read complete in 10 of 10 in this call). Pilot codes never enter a test count.
Writes pilot/LETTER/scores.json and read.txt. The test's read (arms W, Rn, Rr; R1-R4) is not written yet.
"""

import argparse
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

S = Path(__file__).resolve().parent
D = S.parents[1]
ROOT = D.parents[1]
sys.path[:0] = [str(D / "causal" / "stage278"), str(D / "causal" / "stage296")]
import score296 as S6  # noqa: E402  (stage 296: the log readers, the held count, the description)

PILOT_SEEDS = tuple(range(16, 21))
UNITS, NEIGHBOURS = 11, 31
HOLD, PILOT_MOST = S6.HOLD, 1
USE = "the rung is the test bank: at most 1 of 5 pilot codes hold the spot's own part"
STRONG = "the rung is too strong: 2 or more of 5 pilot codes hold the spot's own part"
NEXT = {"a": "rung B is built, gated and piloted the same way",
        "b": "the stage ends: no spot was found that the scans show and the whole-brain code misses"}


def stem(letter):
    return f"ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s302{letter}_codebatch_predict0_c{UNITS}_20k"


def run_name(letter, seed):
    return f"{stem(letter)}_s{seed}"


def pilot_rule(held, n):
    if n != len(PILOT_SEEDS):
        return f"not read: {n} of {len(PILOT_SEEDS)} pilot codes"
    return USE if held <= PILOT_MOST else STRONG


def gate_c(letter, names):
    """The trainer copy's checksum, and each run's recorded arguments against stage 277's E10 run."""
    got = hashlib.sha256((D / "causal" / "stage267" / "warm.py").read_bytes()).hexdigest()[:12]
    reference = json.loads((D / "runs" / S6.REFERENCE / "report.json").read_text())["args"]
    want = {"content_units": str(UNITS), "code_neighbours": str(NEIGHBOURS),
            "bank": f"{D.relative_to(ROOT)}/bank_causal_nofield_fixedpos_s302{letter}"}
    bad = []
    for name in names:
        args = json.loads((D / "runs" / name / "report.json").read_text())["args"]
        differ = {k for k in set(args) | set(reference) if args.get(k) != reference.get(k)}
        if differ - S6.MAY_DIFFER or any(args.get(k) != v for k, v in want.items()):
            bad.append(name)
    return {"passes": got == S6.WARM_SHA and not bad,
            "note": f"warm.py {got}; {len(names) - len(bad)} of {len(names)} runs' arguments are stage 277's E10 command "
                    "but for the bank, width, seed and kept checkpoints" + ("" if not bad else "; differ: " + ", ".join(bad))}


def pilot(letter, workers):
    import tally as T

    jobs, done, unfinished, loss_pairs = [], [], [], []
    for seed in PILOT_SEEDS:
        name = run_name(letter, seed)
        text = S6.log_text(name)
        bundle = S / "bundles" / f"{name}.npz"
        if not (S6.finished(text) and bundle.exists()):
            unfinished.append(name)
            continue
        done.append(name)
        loss_pairs.append(S6.losses(text))
        jobs.append((f"p_s{seed}", "p", str(bundle.relative_to(ROOT))))
        floor = S / "bundles" / f"{name}.floor.npz"
        if floor.exists():
            jobs.append((f"f_s{seed}", "f", str(floor.relative_to(ROOT))))
    if not done:
        raise SystemExit("no finished pilot run with a bundle yet")
    e10 = json.loads((D / "causal" / "stage277" / "a10.json").read_text())
    jobs += [(f"g_{label}", "g", row["path"]) for label, row in e10.items() if label.startswith("e10_")]
    with ProcessPoolExecutor(workers) as pool:
        rows = dict(pool.map(T.one, jobs))
    names = rows[jobs[0][0]]["names"]
    if names[3] != "spot" or len(names) != 8:
        raise SystemExit(f"the bundles' factors are {names}: not this stage's eight")
    for label, _, path in jobs:
        if label.startswith(("p_", "f_")):
            meta = json.loads(str(np.load(ROOT / path, allow_pickle=True)["meta"]))
            if "stage302" not in meta:
                raise SystemExit(f"{path} was not written by bundle302.py")
    bank = json.loads((S / "gates" / letter / "gates.json").read_text())
    reference = [row for label, row in rows.items() if label.startswith("g_")]
    gates = {
        "bank": {"passes": bool(bank["passes"] and bank["brain_bar"]),
                 "note": f"rung {letter.upper()}'s bank gates B0-B3 and S " + ("pass" if bank["passes"] else "FAIL")
                         + f"; the spot's own part from the cube {bank['read_cube_lower_view']['spot']:.2f}, brain "
                           f"{bank['read_cube_lower_view']['brain']:.2f}"},
        "C": gate_c(letter, done),
        "T": {"passes": not unfinished, "note": f"{len(done)} of {len(PILOT_SEEDS)} runs end in DONE after step {S6.STEPS}"
              + ("" if not unfinished else "; not finished: " + ", ".join(unfinished))},
        "G": {"passes": len(reference) == 10 and all(row["complete"] for row in reference),
              "note": f"stage 277's E10 codes read complete in {sum(row['complete'] for row in reference)} of {len(reference)}"},
    }
    trained = [rows[f"p_s{seed}"] for seed in PILOT_SEEDS if f"p_s{seed}" in rows]
    floors = [rows[f"f_s{seed}"] for seed in PILOT_SEEDS if f"f_s{seed}" in rows]
    i = names.index("spot")
    held = S6.held_count(trained, names, "spot")
    report = {
        "letter": letter, "codes": len(trained), "held": held,
        "spot_reads": {f"s{seed}": [rows[f"p_s{seed}"]["T1"]["r2"][i], rows[f"p_s{seed}"]["FLAIR"]["r2"][i]]
                       for seed in PILOT_SEEDS if f"p_s{seed}" in rows},
        "complete": int(sum(row["complete"] for row in trained)),
        "described": S6.describe(trained, names),
        "floor": S6.describe(floors, names) if floors else None,
        "loss": [list(pair) for pair in loss_pairs],
    }
    if all(cell["passes"] for cell in gates.values()):
        report["rule"] = pilot_rule(held, len(trained))
        report["next"] = "the test (arms W, Rn, Rr) on this rung" if report["rule"] == USE else (
            NEXT[letter] if report["rule"] == STRONG else "the pilot is finished first")
    else:
        report["rule"] = "not read: a gate fails"
        report["next"] = "the failing gate is looked at first"
    out = S / "pilot" / letter
    out.mkdir(parents=True, exist_ok=True)
    (out / "scores.json").write_text(json.dumps({"rows": rows, "report": report, "gates": gates}, indent=1) + "\n")
    text = show(report, names, gates)
    (out / "read.txt").write_text(text + "\n")
    print(text)


def show(report, names, gates):
    lines = [f"Stage 302, the pilot on rung {report['letter'].upper()} (whole brain, {UNITS} units, seeds "
             f"{PILOT_SEEDS[0]}-{PILOT_SEEDS[-1]}; these codes never enter a test count)", "Gates:"]
    lines += [f"   {key}: {'passes' if cell['passes'] else 'FAILS'}: {cell['note']}" for key, cell in gates.items()]
    lines.append(f"The spot's own part is held (at {HOLD} or more in both views) in {report['held']} of {report['codes']} codes")
    lines.append("   per code (T1 / FLAIR): " + ", ".join(f"{k} {a:+.2f} / {b:+.2f}" for k, (a, b) in report["spot_reads"].items()))
    lines.append(f"THE PILOT'S RULE: {report['rule']}")
    lines.append(f"   next: {report['next']}")
    lines.append(f"Described: complete (stage 96's rule) in {report['complete']} of {report['codes']}; each own part's "
                 "median lower-view read and how many codes hold it:")
    lines.append("   " + ", ".join(f"{n} {report['described'][n]['median']:+.2f} ({report['described'][n]['held']})" for n in names))
    if report["floor"]:
        lines.append("   the untrained twins: " + ", ".join(f"{n} {report['floor'][n]['median']:+.2f}" for n in names))
    lines.append("   training InfoNCE at step 50 -> 20,000: " + ", ".join(
        "? -> ?" if a is None or b is None else f"{a:.2f} -> {b:.2f}" for a, b in report["loss"]))
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=("pilot",))
    p.add_argument("letter", choices=("a", "b"))
    p.add_argument("--workers", type=int, default=5)
    a = p.parse_args()
    pilot(a.letter, a.workers)


if __name__ == "__main__":
    main()

"""Stage 259's reading (rule R259 and gates G1, G2, G4 in NOTES.md, written before the runs): stage 250's ten 8-unit
codes, trained on 20,000 subjects, continued to 200,000 steps in nine blocks of 20,000.

    python causal/stage259/summary.py causal/stage259

Reads a.json (the non-linear reading, which decides) and detect.json (the linear reading) from the folder, and each
block's report.json, log and export. Labels: n2k_sN is the reference (stage 76 B), at020k_sN stage 250's code, atEEEk_sN
the block that ends at EEE thousand steps. Gate G3 (A100s only, every move reported) is read by hand from the jobs'
pod tables; this prints how often each job started.
"""

import json
import re
import sys
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parents[2]
SEEDS = range(6, 16)
ENDS = range(40, 201, 20)  # thousands of steps at the end of blocks 1 to 9
VIEWS = ("T1", "FLAIR")
P = "ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_n20k_abl_codebatch_predict1_c8_20k_a100"
# stored verdicts that must come out the same in this stage's calls (gate G4)
STORED = {
    "n2k": ({6, 10, 11, 12, 13, 15}, {6, 10, 11, 12, 13}),  # stages 76 B and 110, read again in stage 250
    "at020k": ({7, 8, 10, 14}, {8, 10, 14}),  # stage 250
}
MAY_DIFFER = {"out", "seed", "init_run", "carry_state"}  # gate G2: a block's settings against stage 250's run
# Gate G1: a block's first evaluation against the last one of the run before, median difference over the measures. The
# same model gives 0 on one machine type and 3e-6 to 4e-6 between the cluster's A100 and the PC's GPU (one
# ill-conditioned measure alone differs by .1); models 2,000 steps apart give .006 or more (stage 250's 90 pairs).
SAME_MODEL = 1e-4
BLOCK_STEPS, EVERY = 20000, 2000
DRAFT = {
    "changes": "draft B: C4 is reworded",
    "unresolved": "draft C: C4 is limited to 2,000 subjects",
    "stands": "draft A: C4 stands, with both controls",
}


def rule_r259(n):
    if n >= 9:
        return "changes"
    return "stands" if n <= 7 else "unresolved"


def run_name(end, seed):
    """The run that ends at ``end`` thousand steps: stage 250's at 20, this stage's blocks after it."""
    return f"{P}_s{seed}" if end == 20 else f"{P}_to{end:03d}k_s{seed}"


def label(end, seed):
    return f"at{end:03d}k_s{seed}"


def log_facts(path):
    """(finished, prediction loss over the first 50 steps). A log that a restarted pod wrote over can hold NUL bytes
    and a few lines of the earlier attempt near its top, so the last matching line counts."""
    if not Path(path).exists():
        return False, None
    lines = Path(path).read_bytes().replace(b"\0", b"").decode("utf-8", "replace").splitlines()
    first = [m.group(1) for m in (re.match(r"step +50 global \S+ predict (\S+)", line) for line in lines) if m]
    return "DONE" in lines, (float(first[-1]) if first else None)


def history(runs, end, seed):
    path = Path(runs) / run_name(end, seed) / "report.json"
    return json.loads(path.read_text()) if path.exists() else None


def differences(a, b):
    """Absolute differences between two nested evaluation records, one per number (inf where their shapes differ)."""
    if isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys():
        return [d for k in a for d in differences(a[k], b[k])]
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [d for x, y in zip(a, b) for d in differences(x, y)]
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return [abs(a - b)]
    return [0.0 if a == b else float("inf")]


def gates(runs, logs, ends=ENDS, notes=None):
    """Failures of G1 (the chain is whole) and G2 (only the length changed), as text lines. ``notes`` collects the
    starts whose first evaluation repeats the run before within SAME_MODEL but not exactly."""
    failed = []
    notes = [] if notes is None else notes
    for seed in SEEDS:
        base = history(runs, 20, seed)
        if base is None:
            failed.append(f"G1 s{seed}: stage 250's report is missing")
            continue
        before = base
        for b, end in enumerate(ENDS, start=1):
            if end not in ends:
                break
            name, tag = run_name(end, seed), f"s{seed} block {b} (to {end},000)"
            report = history(runs, end, seed)
            if not log_facts(Path(logs) / f"{name}.log")[0] or report is None:
                failed.append(f"G1 {tag}: not finished, or not copied back")
                break
            steps = [row["step"] for row in report["history"]]
            if steps != list(range(0, BLOCK_STEPS + 1, EVERY)):
                failed.append(f"G1 {tag}: evaluations at {steps[:3]}...{steps[-1:]}, not every {EVERY} to {BLOCK_STEPS}")
            gaps = differences(report["history"][0]["test"], before["history"][-1]["test"])
            if float(np.median(gaps)) > SAME_MODEL:
                failed.append(
                    f"G1 {tag}: its first evaluation is not the last one of the run before "
                    f"(median difference {np.median(gaps):.3g}, largest {max(gaps):.3g})"
                )
            elif max(gaps) > 0:
                notes.append(f"{tag}: median difference {np.median(gaps):.2g}, largest {max(gaps):.2g}")
            args = report["args"]
            if Path(args.get("init_run", "")).parent.name != run_name(end - 20, seed):
                failed.append(f"G1 {tag}: started from {args.get('init_run')}")
            differ = {k for k in set(args) | set(base["args"]) if args.get(k) != base["args"].get(k)}
            if differ - MAY_DIFFER:
                failed.append(f"G2 {tag}: settings differ from stage 250's run: {sorted(differ - MAY_DIFFER)}")
            if args.get("seed") != str(seed + 1000 * b) or args.get("carry_state") != "True":
                failed.append(f"G2 {tag}: seed {args.get('seed')}, carry_state {args.get('carry_state')}")
            before = report
    return failed


def top1(code, rows=1000):
    """How often a subject's other view is the nearest among the first ``rows`` subjects, by cosine, each view
    standardized over them; the mean of T1 to FLAIR and FLAIR to T1 (stage 250's summary.top1)."""
    z = [np.asarray(v[:rows], dtype=np.float64) for v in code]
    z = [(v - v.mean(0)) / (v.std(0) + 1e-8) for v in z]
    z = [v / np.linalg.norm(v, axis=1, keepdims=True) for v in z]
    similar = z[0] @ z[1].T
    own = np.arange(len(similar))
    return float(((similar.argmax(1) == own).mean() + (similar.argmax(0) == own).mean()) / 2)


def measures(row):
    """The trainer's evaluation of one row: the mean over both views of every code_ measure."""
    return float(np.mean([v for view in ("t1", "flair") for k, v in row["test"][view].items() if k.startswith("code_")]))


def burden(row):
    return float(np.mean([row["test"][view]["code_volume_r2"] for view in ("t1", "flair")]))


def restarts(runs, logs, ends):
    """Plain explanation 3, described: what each block's start did."""
    lines = ["\nthe restarts (plain explanation 3; described)"]
    ratios, first_steps, other_steps, crossings = {}, [], [], []
    for seed in SEEDS:
        chain = [history(runs, 20, seed)] + [history(runs, end, seed) for end in ends]
        series = [(20000 - BLOCK_STEPS + row["step"], burden(row)) for row in chain[0]["history"]]
        for b, (before, report) in enumerate(zip(chain, chain[1:]), start=1):
            rows = report["history"]
            start = log_facts(Path(logs) / f"{run_name(20 + 20 * b, seed)}.log")[1]
            last = before["history"][-1]["loss"].get("predict")
            if start is not None and last:
                ratios.setdefault(b, []).append(start / last)
            changes = [measures(y) - measures(x) for x, y in zip(rows, rows[1:])]
            first_steps.append(changes[0])
            other_steps += changes[1:]
            series += [(20000 * b + row["step"], burden(row)) for row in rows[1:]]
        crossed = next((step for step, value in series if value >= 0.75), None)
        if crossed is not None and crossed > 20000:
            crossings.append((seed, crossed))
    lines.append("   prediction loss over a block's first 50 steps, as a multiple of the last value of the run before")
    lines.append("   (a carried start keeps it near 1; a plain restart about doubles it); median and largest of ten seeds:")
    for b in sorted(ratios):
        r = ratios[b]
        lines.append(f"      block {b}: median {np.median(r):.2f}, largest {max(r):.2f}, at most 1.25 in {sum(x <= 1.25 for x in r)} of {len(r)}")
    if first_steps and other_steps:
        lines.append(
            f"   change in the trainer's evaluations over 2,000 steps: a block's first {np.mean(first_steps):+.4f} "
            f"(SD {np.std(first_steps):.4f}, n {len(first_steps)}), its others {np.mean(other_steps):+.4f} "
            f"(SD {np.std(other_steps):.4f}, n {len(other_steps)})"
        )
    at_start = [f"s{s}" for s, step in crossings if step % BLOCK_STEPS == EVERY]
    lines.append(
        f"   burden first read at .75 during this stage: {len(crossings)} codes "
        f"({', '.join(f's{s} at {step:,}' for s, step in crossings) or 'none'}); in a block's first 2,000 steps: "
        f"{len(at_start)} ({', '.join(at_start) or 'none'}; 1 in 10 expected if restarts do nothing)"
    )
    return lines


def read(folder, runs=D / "runs", logs=D / "logs", pool=D / "causal" / "pool"):
    """(result, text). ``result`` is None when rule R259 cannot be read."""
    folder = Path(folder)
    kernel = json.loads((folder / "a.json").read_text())
    linear = json.loads((folder / "detect.json").read_text())["rows"]
    lines = [
        "== Stage 259: stage 250's 8-unit codes (20,000 subjects) trained on to 200,000 steps, in blocks of 20,000",
        "   complete: kernel readout, last own-part direction and ventricle-burden worst direction >= .40 in both views",
        "   holds: the same two with a linear readout",
    ]
    have = lambda name: name in kernel and name in linear  # noqa: E731
    ends = [20] + [end for end in ENDS if all(have(label(end, s)) for s in SEEDS)]
    missing = [name for arm in STORED for s in SEEDS if not have(name := f"{arm}_s{s}")]
    if missing:
        return None, "\n".join([*lines, f"NOT READ: the reference and stage 250's codes must be in the same calls; missing {', '.join(missing)}"]) + "\n"
    complete = {end: {s for s in SEEDS if kernel[label(end, s)]["holds_kernel"]} for end in ends}
    holds = {end: {s for s in SEEDS if linear[label(end, s)]["holds"]} for end in ends}
    lines.append("\n   steps (thousands)   " + " ".join(f"{end:>4d}" for end in ends) + "    at the last end: kernel last, linear last (T1/FLAIR)")
    for s in SEEDS:
        k, l = kernel[label(ends[-1], s)], linear[label(ends[-1], s)]
        values = "/".join(f"{k[v]['kernel'][0]:.2f}" for v in VIEWS) + "  " + "/".join(f"{x:+.2f}" for x in l["last"])
        lines.append(f"   s{s:<3d} complete       " + " ".join(f"{'+' if s in complete[end] else '-':>4s}" for end in ends) + f"    {values}")
        lines.append("        holds          " + " ".join(f"{'+' if s in holds[end] else '-':>4s}" for end in ends))
    lines.append("   complete, of 10     " + " ".join(f"{len(complete[end]):>4d}" for end in ends))
    lines.append("   holds, of 10        " + " ".join(f"{len(holds[end]):>4d}" for end in ends))
    stored = {arm: ({s for s in SEEDS if kernel[f"{arm}_s{s}"]["holds_kernel"]}, {s for s in SEEDS if linear[f"{arm}_s{s}"]["holds"]}) for arm in STORED}
    failed = [
        f"G4 {arm}: reads complete {sorted(stored[arm][0])}, holds {sorted(stored[arm][1])}; stored complete "
        f"{sorted(STORED[arm][0])}, holds {sorted(STORED[arm][1])}"
        for arm in STORED
        if stored[arm] != STORED[arm]
    ]
    notes = []
    failed += gates(runs, logs, ends[1:], notes)
    if ends[-1] != 200 or len(ends) != 10:
        failed.append(f"blocks scored so far end at {ends[-1]},000 steps ({len(ends) - 1} of 9): rule R259 is read at 200,000")
    if failed:
        lines.append("\nNOT READ (rule R259):")
        lines += [f"   {line}" for line in failed[:40]]
        if any(line.startswith("G") for line in failed):
            return None, "\n".join(lines) + "\n"
    else:
        lines.append("\ngates G1 (the chain is whole), G2 (only the length changed) and G4 (the scoring has not changed) pass")
    if notes:
        lines.append(f"G1, first evaluations that repeat the run before within {SAME_MODEL:g} but not exactly: {len(notes)}")
        lines += [f"   {note}" for note in notes[:12]]
    result = None
    if not failed:
        k_new, l_new = len(complete[200]), len(holds[200])
        verdict, linear_verdict = rule_r259(k_new), rule_r259(l_new)
        lines += [
            f"complete at 200,000 steps (decides): {k_new} of 10; at 20,000 steps {len(complete[20])} of 10; "
            f"the reference {len(STORED['n2k'][0])} of 10",
            f"holds at 200,000 steps (described):  {l_new} of 10; at 20,000 steps {len(holds[20])} of 10; "
            f"the reference {len(STORED['n2k'][1])} of 10",
            f"RULE R259: {verdict}. {DRAFT[verdict]}",
            f"the same cut on the linear reading: {linear_verdict}",
        ]
        if verdict != "changes" and linear_verdict == "changes":
            lines.append("the linear count passes the cut and the non-linear one does not: check the readouts before any wording")
        elif verdict != linear_verdict:
            lines.append("the two readings disagree: the non-linear one decides; give both counts")
        result = {"complete": k_new, "holds": l_new, "verdict": verdict, "linear_verdict": linear_verdict}
    lines.append(f"\npaired by seed, 20,000 steps against {ends[-1]},000 (described)")
    for name, sets in (("complete", complete), ("holds", holds)):
        up, down = sorted(sets[ends[-1]] - sets[20]), sorted(sets[20] - sets[ends[-1]])
        lines.append(f"   {name}: gained {['s%d' % s for s in up]}, lost {['s%d' % s for s in down]}".replace("'", ""))
        since = {s: min(end for end in ends if all(s in sets[e] for e in ends if e >= end)) for s in sorted(sets[ends[-1]])}
        lines.append("   " + name + " without a break since (thousand steps): " + (", ".join(f"s{s} {v}" for s, v in since.items()) or "none"))
    if len(ends) >= 3:
        lines.append(f"\nsettled? complete at the last three ends ({', '.join(str(e) for e in ends[-3:])}): " + ", ".join(str(len(complete[e])) for e in ends[-3:]))
    last = [history(runs, ends[-1], s) for s in SEEDS]
    if all(last):
        change = np.mean([measures(h["history"][-1]) - measures(h["history"][-2]) for h in last])
        lines.append(
            f"change in the trainer's evaluations over the last 2,000 steps: {change:+.4f} "
            "(stage 250 at 20,000 steps +.014, the reference +.003)"
        )
    if len(ends) > 1 and all(history(runs, end, s) for end in ends for s in SEEDS):
        lines += restarts(runs, logs, ends[1:])
    gaps = {}
    for end in ends:
        exports = [Path(pool) / f"{run_name(end, s)}.npz" for s in SEEDS]
        if all(path.exists() for path in exports):
            codes = [np.load(path) for path in exports]
            gaps[end] = float(np.mean([top1(d["code_train"]) - top1(d["code_test"]) for d in codes]))
    if gaps:
        lines.append("\nmemorising (plain explanation 5): top-1, training minus test subjects, mean of ten seeds (the reference +.073)")
        lines.append("   " + "  ".join(f"{end}k {gap:+.3f}" for end, gap in gaps.items()))
    if result is not None:
        result["gaps"] = gaps
    return result, "\n".join(lines) + "\n"


def main(folder):
    print(read(folder)[1], end="")
    for tag in "abc":
        path = Path(folder) / "logs" / f"stage259_{tag}.log"
        if path.exists():
            starts = [line for line in path.read_text(errors="replace").splitlines() if "stage 259 job on" in line]
            print(f"job {tag} started {len(starts)} time(s): " + "; ".join(line[:19] + " on " + line.split(" on ")[1].split(":")[0] for line in starts))
    print("gate G3 (A100s only, every move reported) is read from the jobs' records: logs/runai_describe_*.txt (Run:ai, jobs a and b), create_sacct.txt (CREATE, job c)")


if __name__ == "__main__":
    main(sys.argv[1])

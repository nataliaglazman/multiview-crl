"""Stage 326's rule 1 read on its own (written 24 Dec, 08:45, while the last ten of its 20 runs still trained): is the feature lost by the
whole-brain code of 11 units? Ten seeds with each kind of batches. The rule, the bar, the lengths and the gates are those of rules326.py and
scorelong326.py, whose verdict reads the same codes again once every run of the test is there. From the repository root:

    python causal/stage326/rule1_326.py s326a40          -> run/rule1_s326a40.txt, .json; reads kept in run/rule1_reads_s326a40.json
    python causal/stage326/rule1_326.py s326a40 6-10     fewer seeds: shows the reads, no rule, writes nothing but --out's files"""

import json
import statistics
import sys
from pathlib import Path

import scorelong326 as L

Q, R, HERE = L.Q, L.R, L.HERE


def main(tag, seeds, out, final):
    names, own, _ = Q.people(L.D / f"bank_causal_nofield_fixedpos_{tag}")
    runs = {(k, s): L.run_name(tag, k, 11, s) for k in R.KINDS for s in seeds}
    problems = L.run_gate({n: L.settings(tag, k, 11, s) for (k, s), n in runs.items()})
    jobs = {f"whole {k} s{s} @{step}": ([n], step, [11]) for step in L.READ_AT for (k, s), n in runs.items()}
    reads = Q.read_all(jobs, L.Codes(HERE / "bundles", own, names), own, out / f"rule1_reads_{tag}.json")
    cell = lambda k, step, i: [L.lower(reads, f"whole {k} s{s} @{step}", i) for s in seeds]
    pairs = {k: [L.losses(Q.S6.log_text(runs[k, s])) for s in seeds] for k in R.KINDS}
    high = {k: max((b / a if a and b else float("inf")) for a, b in pairs[k]) for k in R.KINDS}
    brain = {k: sum(x >= R.HOLD for x in cell(k, L.STEPS, names.index("brain"))) for k in R.KINDS}
    slow = [k for k in R.KINDS if high[k] > R.LOSS or brain[k] < .8 * len(seeds)]
    lines = [f"Stage 326, rule 1 on {tag}: the whole-brain code of 11 units, 50,000 steps, seeds {seeds[0]}-{seeds[-1]} (a read: own-part R2, lower of T1 and FLAIR; held: {R.HOLD:g} or more)",
             f"  gate, runs: {'passes' if not problems else 'FAILS'}: {'; '.join(problems[:6]) or f'{len(runs)} runs, the right trainer and arguments, 50,000 steps'}",
             *(f"  gate, training worked, {k}: {'FAILS' if k in slow else 'passes'}: loss at the end at most {high[k]:.2f} of step 50's (bar {R.LOSS:g}); brain size held in {brain[k]} of {len(seeds)}" for k in R.KINDS)]
    report = {"problems": problems, "slow": slow, "features": {}}
    for f, label in Q.FEATURES.items():
        i, held, climbs = names.index(f), {}, {}
        counts = {k: {step: sum(x >= R.HOLD for x in cell(k, step, i)) for step in R.LENGTHS} for k in R.KINDS}
        for k in R.KINDS:
            held[k], climbs[k] = counts[k][R.best_length(counts[k])], R.climbing(cell(k, R.LATE, i), cell(k, L.STEPS, i))
        word = R.rule1(held, n=len(seeds), climbs=climbs) if not problems and not slow else f"{R.UNREAD}: a gate fails"
        report["features"][f] = {"rule 1": word, "held": held, "climbing": climbs, "counts": counts, "reads": {k: {step: cell(k, step, i) for step in L.READ_AT} for k in R.KINDS}}
        lines.append(f"  RULE 1, {label}: {word}")
        lines += [f"     {k:6s} " + "; ".join(f"{step // 1000}k {L.spell(cell(k, step, i))} (held in {sum(x >= R.HOLD for x in cell(k, step, i))})" for step in L.READ_AT) + (", still climbing" if climbs[k] else "") for k in R.KINDS]
    lines.append(f"  described: every own part, median of the {len(seeds)} codes, and how many hold it ({', '.join(names)})")
    lines += [f"     {k:6s} {step // 1000}k  " + "  ".join(f"{statistics.median(cell(k, step, i)):.2f} ({sum(x >= R.HOLD for x in cell(k, step, i))})" for i in range(len(names))) for k in R.KINDS for step in L.READ_AT]
    if final:
        (out / f"rule1_{tag}.json").write_text(json.dumps(report, indent=1) + "\n")
        (out / f"rule1_{tag}.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    tag, part, where = sys.argv[1], sys.argv[2:3], sys.argv[3:4]
    first, last = map(int, part[0].split("-")) if part else (6, 15)
    seeds = list(range(first, last + 1))
    if part and not where:
        raise SystemExit("fewer seeds: name a scratch folder for the reads")
    main(tag, seeds, Path(where[0]) if where else HERE / "run", final=not part)

"""Stage 326's rule 3 read on its own (written 24 Dec, 14:37, before any 128-unit code of the test existed): does a whole-brain code as wide as the
16 regions together (128 units) hold the feature? Five seeds with each kind of batches, each code read with one kernel and with one kernel per 8
units; the better reading counts. The labels, the rule, the bar, the lengths and the gates are those of scorelong326.py and rules326.py, whose
verdict reads the same codes again once every run of the test is there. Rule 3 speaks only about a feature that the regions give back, so its word
stands here as "if the regions give it back". From the repository root:

    python causal/stage326/rule3_326.py s326a40                  -> run/rule3_s326a40.txt, .json; reads kept in run/rule3_reads_s326a40.json
    python causal/stage326/rule3_326.py s326a40 alike FOLDER     one kind of batches: shows its reads, no rule, writes only to FOLDER

--stand-in N reads the 11-unit codes of seeds 6-10 in place of the wide ones (a rehearsal of everything but the gate on runs)."""

import argparse
import json
import statistics
from pathlib import Path

import scorelong326 as L

Q, R, HERE = L.Q, L.R, L.HERE
SEEDS, HOW = Q.SEEDS["wide"], ("one kernel", "blocks")


def main(tag, kinds, out, final, stand_in=False):
    names, own, _ = Q.people(L.D / f"bank_causal_nofield_fixedpos_{tag}")
    units, blocks = (11, [4, 4, 3]) if stand_in else (128, Q.EIGHT)
    runs = {(k, s): L.run_name(tag, k, units, s) for k in kinds for s in SEEDS}
    problems = L.run_gate({n: L.settings(tag, k, units, s) for (k, s), n in runs.items()})
    jobs = {f"wide {k} s{s} {how} @{step}": ([n], step, [units] if how == HOW[0] else blocks) for step in L.READ_AT for (k, s), n in runs.items() for how in HOW}
    jobs |= {f"untrained wide {k} s{s} {how}": ([n], 0, [units] if how == HOW[0] else blocks) for (k, s), n in runs.items() for how in HOW}
    if not stand_in:
        same = L.wanted(tag)
        assert all(tuple(map(list, (same[k][0], same[k][2]))) == (v[0], v[2]) and same[k][1] == v[1] for k, v in jobs.items()), "the verdict reads other codes"
    out.mkdir(parents=True, exist_ok=True)
    reads = Q.read_all(jobs, L.Codes(HERE / "bundles", own, names), own, out / f"rule3_reads_{tag}.json")
    cell = lambda k, step, i: [max(L.lower(reads, f"wide {k} s{s} {how} @{step}", i) for how in HOW) for s in SEEDS]
    one = lambda k, step, i, how: [L.lower(reads, f"wide {k} s{s} {how} @{step}", i) for s in SEEDS]
    pairs = {k: [L.losses(Q.S6.log_text(runs[k, s])) for s in SEEDS] for k in kinds}
    high = {k: max((b / a if a and b else float("inf")) for a, b in pairs[k]) for k in kinds}
    count = lambda k, step, i: sum(x >= R.HOLD for x in cell(k, step, i))
    brain = {k: max(count(k, step, names.index("brain")) for step in R.LENGTHS) for k in kinds}
    slow = [k for k in kinds if high[k] > R.LOSS or brain[k] < 4]
    lines = [f"Stage 326, the wide whole-brain code on {tag}: {units} units, 50,000 steps, seeds {SEEDS[0]}-{SEEDS[-1]}, the better of two readings (a read: own-part R2, lower of T1 and FLAIR; held: {R.HOLD:g} or more)",
             *(["REHEARSAL on the 11-unit codes: nothing here is a result"] if stand_in else []),
             f"  gate, runs: {'passes' if not problems else 'FAILS'}: {'; '.join(problems[:6]) or f'{len(runs)} runs, the right trainer and arguments, 50,000 steps'}",
             *(f"  gate, training worked, {k}: {'FAILS' if k in slow else 'passes'}: loss at the end at most {high[k]:.2f} of step 50's (bar {R.LOSS:g}); brain size held in {brain[k]} of {len(SEEDS)}" for k in kinds)]
    first = {f: v["rule 1"] for f, v in json.loads((HERE / "run" / f"rule1_{tag}.json").read_text())["features"].items()}
    report = {"problems": problems, "slow": slow, "features": {}}
    for f, label in Q.FEATURES.items():
        i = names.index(f)
        untrained = max(L.lower(reads, k, i) for k in reads if k.startswith("untrained wide"))
        counts = {k: {step: count(k, step, i) for step in R.LENGTHS} for k in kinds}
        held = {k: counts[k][R.best_length(counts[k])] for k in kinds}
        climbs = {k: R.climbing(cell(k, R.LATE, i), cell(k, L.STEPS, i)) for k in kinds}
        if problems or slow:
            word = f"{R.UNREAD}: a gate fails"
        elif first[f] != R.LOST:
            word = f"{R.UNREAD}: rule 1 says {first[f]}"
        elif untrained >= R.HOLD:
            word = f"{R.UNREAD}: an untrained code reads {untrained:.2f}"
        else:
            word = R.rule3(held, climbs=climbs)
        report["features"][f] = {"rule 3, if the regions give it back": word, "held": held, "climbing": climbs, "counts": counts, "untrained": untrained,
                                 "reads": {k: {step: cell(k, step, i) for step in L.READ_AT} for k in kinds}}
        lines.append(f"  RULE 3, {label}, if the regions give it back: {word}" if final else f"  {label}: no rule is read here")
        for k in kinds:
            lines.append(f"     {k:6s} " + "; ".join(f"{step // 1000}k {L.spell(cell(k, step, i))} (held in {count(k, step, i)})" for step in L.READ_AT) + (", still climbing" if climbs[k] else ""))
            lines.append(f"            at 50k with one kernel {L.spell(one(k, L.STEPS, i, HOW[0]))}, with one per 8 units {L.spell(one(k, L.STEPS, i, HOW[1]))}")
        lines.append(f"     untrained codes, the highest: {untrained:.2f} (must stay below {R.HOLD:g})")
    lines.append(f"  described: every own part, median of the five codes, and how many hold it ({', '.join(names)})")
    lines += [f"     {k:6s} {step // 1000}k  " + "  ".join(f"{statistics.median(cell(k, step, i)):.2f} ({count(k, step, i)})" for i in range(len(names))) for k in kinds for step in L.READ_AT]
    stem = f"rule3_{tag}" + ("" if final else "_part")
    (out / f"{stem}.json").write_text(json.dumps(report, indent=1) + "\n")
    (out / f"{stem}.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("tag")
    p.add_argument("kind", nargs="?", choices=R.KINDS)
    p.add_argument("folder", nargs="?", type=Path)
    p.add_argument("--stand-in", action="store_true")
    a = p.parse_args()
    if (a.kind or a.stand_in) and not a.folder:
        raise SystemExit("a part or a rehearsal: name a scratch folder for the reads")
    main(a.tag, (a.kind,) if a.kind else R.KINDS, a.folder or HERE / "run", final=not a.kind, stand_in=a.stand_in)

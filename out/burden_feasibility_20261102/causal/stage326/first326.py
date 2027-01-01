"""Stage 326's first part (NOTES.md, 23 Dec 20:28; the rule as functions in rules326.py): the two regions that contain the spot, g01 and g09,
both kinds of batches, seeds 6-10. The two codes of a seed are read side by side. From the repository root:

    python causal/stage326/first326.py s326a40        -> run/first_s326a40.txt, .json; the reads are kept in run/first_reads_s326a40.json

--folder F reads F/bundles and writes to F/run (a rehearsal on stand-in codes: the gate on runs is then not read, and the text says so)."""

import argparse
import json
import statistics
from pathlib import Path

import scorelong326 as L

Q, R, HERE = L.Q, L.R, L.HERE
PAIR = tuple(L.PAIR)


def runs(tag, kind, seed):
    return [L.run_name(f"{tag}_{g}", kind, Q.UNITS["regions"], seed) for g in PAIR]


def wanted(tag):
    out = {}
    for kind in R.KINDS:
        for s in L.FIVE:
            out |= {f"pair {kind} s{s} @{step}": (runs(tag, kind, s), step, [8, 8]) for step in L.READ_AT}
            out |= {f"{g} {kind} s{s} @{step}": ([n], step, [8]) for step in R.LENGTHS for g, n in zip(PAIR, runs(tag, kind, s))}
            out[f"untrained pair {kind} s{s}"] = runs(tag, kind, s), 0, [8, 8]
    return out


def main(tag, folder):
    rehearsal = folder != HERE
    (folder / "run").mkdir(parents=True, exist_ok=True)
    names, own, _ = Q.people(L.D / f"bank_causal_nofield_fixedpos_{tag}")
    reads = Q.read_all(wanted(tag), L.Codes(folder / "bundles", own, names), own, folder / "run" / f"first_reads_{tag}.json")
    spot, brain = names.index("spot"), names.index("brain")
    pairs = lambda k, step, i=spot: [L.lower(reads, f"pair {k} s{s} @{step}", i) for s in L.FIVE]
    problems, worked, live = [], None, list(R.KINDS)
    if not rehearsal:
        want = {n: L.settings(f"{tag}_{g}", k, 8, s) for k in R.KINDS for s in L.FIVE for g, n in zip(PAIR, runs(tag, k, s))}
        problems = L.run_gate(want)
        worked = R.trained({k: [(n, *L.losses(Q.S6.log_text(n))) for s in L.FIVE for n in runs(tag, k, s)] for k in R.KINDS},
                           {k: max(sum(x >= R.HOLD for x in pairs(k, step, brain)) for step in R.LENGTHS) for k in R.KINDS})
        live = [k for k in R.KINDS if worked[k]["passes"]]
    climbs = {k: R.climbing(pairs(k, R.LATE), pairs(k, L.STEPS)) for k in R.KINDS}
    out = {k: R.ruled_out({step: pairs(k, step) for step in R.LENGTHS}, climbs[k]) for k in R.KINDS}
    untrained = max(L.lower(reads, k, spot) for k in reads if k.startswith("untrained pair"))
    word = R.first_part({k: out[k] for k in live}, untrained) if not problems else f"{R.UNREAD}: a gate fails"
    lines = [f"Stage 326, the first part on {tag}: g01 and g09 side by side, 50,000 steps (a read: own-part R2, lower of T1 and FLAIR; held: {R.HOLD:g} or more)"]
    if rehearsal:
        lines.append(f"REHEARSAL on the codes in {folder}: nothing here is a result")
    else:
        lines.append(f"  gate, runs: {'passes' if not problems else 'FAILS'}: {'; '.join(problems[:6]) or '20 runs, the right trainer and arguments, 50,000 steps'}")
        lines += [f"  gate, training worked, {k} batches: {'passes' if c['passes'] else 'FAILS'}: loss at the end at most {'(not found)' if c['highest'] is None else format(c['highest'], '.2f')} of step 50's (bar {R.LOSS:g}); brain size held in {c['brain']} of 5 pairs"
                  for k, c in worked.items()]
    lines.append(f"  untrained pairs read the spot at most {untrained:.2f} (must stay below {R.HOLD:g})")
    for k in R.KINDS:
        lines.append(f"  the spot, {k:6s}" + "; ".join(f"{step // 1000}k {L.spell(pairs(k, step))} (held in {sum(x >= R.HOLD for x in pairs(k, step))} of 5)" for step in L.READ_AT)
                     + f": {'ruled out' if out[k] else 'not ruled out'}{', still climbing' if climbs[k] else ''}")
    follow = [k for k in R.KINDS if not out[k]] if word == R.FOLLOW else []
    lines += [f"  THE FIRST PART: {word}", f"  KINDS THAT FOLLOW: {' '.join(follow) or 'none'}", f"  described: every own part, median of the five pairs ({', '.join(names)})"]
    for k in R.KINDS:
        lines += [f"    {k:6s} {step // 1000}k  " + L.spell(statistics.median(pairs(k, step, i)) for i in range(len(names))) for step in L.READ_AT]
        lines += [f"    {k:6s} {step // 1000}k  the spot from one region alone: " + "; ".join(f"{g} {L.spell(L.lower(reads, f'{g} {k} s{s} @{step}', spot) for s in L.FIVE)}" for g in PAIR) for step in R.LENGTHS]
    (folder / "run" / f"first_{tag}.json").write_text(json.dumps({"word": word, "ruled out": out, "climbing": climbs, "untrained": untrained, "problems": problems, "trained": worked,
                                                                   "spot": {k: {step: pairs(k, step) for step in L.READ_AT} for k in R.KINDS}}, indent=1) + "\n")
    (folder / "run" / f"first_{tag}.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("tag")
    p.add_argument("--folder", type=Path, default=HERE)
    a = p.parse_args()
    main(a.tag, a.folder.resolve())

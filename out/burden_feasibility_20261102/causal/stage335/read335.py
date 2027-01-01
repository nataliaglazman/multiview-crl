"""Stage 335's read (rules in NOTES.md and rules335.py): do the whole-brain network and region g01 learn the spot once the other features are hidden?
Stage 326's reader, bar, gates on runs and "still climbing", on ten runs of 50,000 steps. From the repository root:

    python causal/stage335/read335.py                    -> run/read.txt, run/scores.json; the reads are kept in run/reads.json
    python causal/stage335/read335.py rehearse FOLDER    stage 326's own runs in their place (known: both arms 0 of 5), written to FOLDER"""

import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "stage326"), str(HERE)]
import rules335 as T  # noqa: E402
import scorelong326 as L  # noqa: E402

Q, R = L.Q, L.R
SEEDS = range(6, 11)
STEPS = (0, 10000, 20000, 30000, 40000, 50000)
ARMS = {"W": ("the whole brain, 11 units", "", 11), "R": ("region g01, 8 units", "_g01", 8)}


def main(tag, bundles, out, rehearsal):
    out.mkdir(parents=True, exist_ok=True)
    names, own, _ = Q.people(L.D / f"bank_causal_nofield_fixedpos_{tag}")
    spot, brain = names.index("spot"), names.index("brain")
    runs = {(a, s): L.run_name(tag + end, "alike", units, s) for a, (_, end, units) in ARMS.items() for s in SEEDS}
    problems = L.run_gate({n: L.settings(tag + ARMS[a][1], "alike", ARMS[a][2], s) for (a, s), n in runs.items()})
    if not rehearsal:
        scans = HERE / "gates" / "gates.json"
        if not scans.exists() or not json.loads(scans.read_text())["passes"]:
            problems.append("the gate on the scans did not pass or was not read")
    reads = Q.read_all({f"{a} s{s} @{k}": ([n], k, [ARMS[a][2]]) for k in STEPS for (a, s), n in runs.items()}, L.Codes(bundles, own, names), own, out / "reads.json")
    cell = lambda a, k, i=spot: [L.lower(reads, f"{a} s{s} @{k}", i) for s in SEEDS]
    held = lambda a, k, i=spot: sum(x >= R.HOLD for x in cell(a, k, i))
    lines = [f"Stage 335 on {tag}: is the spot learned when only brain size and the spot differ between people? 50,000 steps, seeds 6-10 (a read: own-part R2, lower of T1 and FLAIR; held: {R.HOLD:g} or more)"]
    if rehearsal:
        lines.append("REHEARSAL on stage 326's runs, every feature visible: nothing here is a result of stage 335")
    lines.append(f"  gate, scans and runs: {'passes' if not problems else 'FAILS'}: {'; '.join(problems[:6]) or 'the right scans, trainer and arguments, 50,000 steps'}")
    words, report = {}, {"problems": problems, "arms": {}}
    for a, (label, _, _) in ARMS.items():
        climbs, floor, big = R.climbing(cell(a, R.LATE), cell(a, L.STEPS)), max(cell(a, 0)), held(a, L.STEPS, brain)
        pairs = [L.losses(Q.S6.log_text(runs[a, s])) for s in SEEDS]
        good = not problems and big >= 4 and floor < R.HOLD
        words[a] = T.arm(held(a, L.STEPS), len(SEEDS), climbs) if good else "not read: a gate fails"
        lines += [f"  {label}: THE SPOT IS {words[a].upper()}: held in {held(a, L.STEPS)} of 5 at 50,000 steps" + (", still climbing" if climbs else ""),
                  *(f"     {k // 1000:>2}k  {L.spell(cell(a, k))}   median {statistics.median(cell(a, k)):.2f}" for k in STEPS),
                  f"     brain size held in {big} of 5; untrained codes read the spot at most {floor:.2f}; loss at the end over loss at step 50: " + " ".join(f"{b / x:.2f}" if x and b else "?" for x, b in pairs)]
        report["arms"][a] = {"word": words[a], "climbing": climbs, "brain": big, "untrained": floor, "losses": pairs, "spot": {k: cell(a, k) for k in STEPS}}
    report["words"] = T.words(words["W"], words["R"])
    lines += [f"  THE ANSWER: {report['words']}", f"  described: every own part at 50,000 steps, median of five ({', '.join(names)}); the hidden features should read about 0"]
    lines += [f"     {a}  " + L.spell(statistics.median(cell(a, L.STEPS, i)) for i in range(len(names))) for a in ARMS]
    (out / "scores.json").write_text(json.dumps(report, indent=1) + "\n")
    (out / "read.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    if sys.argv[1:2] == ["rehearse"]:
        main("s326a40", HERE.parent / "stage326" / "bundles", Path(sys.argv[2]), True)
    else:
        main("s335b", HERE / "bundles", HERE / "run", False)

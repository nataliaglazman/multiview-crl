"""Stage 302's added arm Wr, the whole brain with random batches: its read (rules in causal/stage302/NOTES.md, "The
added arm", written 22 Dec 23:13 before any run of it existed).

    python causal/stage302/wr302.py read [--workers 6]                    (from the repository root)
    python causal/stage302/wr302.py read --stand-in w|rr [--tasks 10]     (testing: a test arm's codes in Wr's place;
                                                                           writes smoke/wr_ARM/, never a result)

Everything is read by test302.py's and effect302.py's own functions, so Wr is read as W, Rn and Rr were.

  gates    the test's bank and pilot gates; C (each run's arguments are W's command with random batches); T (ten logs
           end in DONE after step 20,000); G (stage 277's ten E10 codes read complete in 10 of 10 in this call).
  control  the region arms' control: the loss at least halved in every run, brain's own part held in 8 or more codes.
           If it fails the arm is "not trained" and the reading is "not decided".
  reading  from the number of codes that hold the spot's own part: 0-2 the test's reading stands with random batches
           on both sides; 8-10 the batches, not the region; 3-7 not decided.
Beside it, no verdict: Rr's count against Wr's (Fisher's exact test, one side); every own part; W joined with Wr's code;
R3's task with Wr's code in the place of Rr's, and the two joins' bias compared fit by fit.
Writes run/scores_wr.json, run/read_wr.txt and run/wr/effect*.
"""

import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

S = Path(__file__).resolve().parent
sys.path.insert(0, str(S))
import test302 as R  # noqa: E402

S6, D, ROOT, SEEDS = R.S6, R.D, R.ROOT, R.SEEDS
ARM = "wr"
STANDS = ("the test's reading stands with random batches on both sides: the region learns the spot more often than the "
          "whole-brain code")
BATCHES = "the batches, not the region"
UNDECIDED = "not decided"
_test_arms = R.arms


def arms(letter):
    """test302's arms and this one, so that its run_name and gate_c know it."""
    stem = f"ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s302{letter}"
    return {**_test_arms(letter), ARM: (f"{stem}_nb1999_codebatch_predict0_c11_20k", 11, 1999, f"bank_causal_nofield_fixedpos_s302{letter}")}


R.arms = arms


def reading(held, trained):
    if not trained:
        return UNDECIDED + " (the arm is not trained)"
    return {R.NOT: STANDS, R.LEARNED: BATCHES}.get(S6.word(held), UNDECIDED)


def fits(path):
    """effect_fits.csv -> (condition, kind, view) -> {(seed, task): error}."""
    out = {}
    with Path(path).open() as f:
        for r in csv.DictReader(f):
            out.setdefault((r["condition"], r["kind"], r["view"]), {})[int(r["seed"]), int(r["task"])] = float(r["error"])
    return out


def joins_compared(mine, theirs, tasks):
    """Per view, with the spot a confounder: bias(W + Wr) - bias(W + Rr), paired by seed and task. The W-alone fits of
    the two files must be the same numbers (the same codes, tasks and folds)."""
    import effect302 as E

    out, boot = {}, E.weights(len(SEEDS), tasks)
    for view in ("T1", "FLAIR"):
        grid = {}
        for label, cell in (("mine", mine), ("theirs", theirs)):
            for kind in ("alone", "joined"):
                grid[label, kind] = np.array([[cell["on", kind, view][s, t] for t in range(tasks)] for s in SEEDS])
        apart = float(np.abs(grid["mine", "alone"] - grid["theirs", "alone"]).max())
        out[view] = {"gap": E.interval(grid["mine", "joined"] - grid["theirs", "joined"], boot), "alone_differs_by": apart}
    return out


def show(report, names, gates, stand_in, tasks):
    lines = ["Stage 302, the added arm Wr: the whole brain, 11 units, random batches (kernel readout, 1,000 test subjects; "
             f"a read is the lower of the two views; held = {R.HOLD} or more)"]
    if stand_in:
        lines.append(f"STAND-IN: arm {stand_in}'s codes in Wr's place, {tasks} effect tasks; nothing here is a result")
    lines.append("")
    lines += [f"gate {g}: {'passes' if c['passes'] else 'FAILS'} ({c['note']})" for g, c in gates.items()]
    cell, c = report["arm"], report["control"]
    lines += ["", f"== Wr: the spot's own part held in {report['held']} of {len(SEEDS)}: {report['word']} (complete by stage 96's rule: {cell['complete']})",
              "   median read  " + " ".join(f"{n[:5]} {cell['parts'][n]['median']:.2f}" for n in names),
              "   codes holding " + " ".join(f"{n[:5]} {cell['parts'][n]['held']}" for n in names),
              f"   the spot, each code: {' '.join(f'{v:.2f}' for v in cell['parts']['spot']['reads'])}",
              "   untrained    " + " ".join(f"{n[:5]} {cell['untrained'][n]['median']:.2f}" for n in names),
              f"   control: the loss halved in {c['loss_halved']} of {c['runs']} runs, brain held in {c['brain_held']}: "
              f"{'passes' if c['passes'] else 'FAILS (the arm reads not trained)'}",
              "", f"THE READING: {report['reading']}", "", "Beside it, no verdict:",
              f"   Rr {report['rr_held']} of 10 against Wr {report['held']} of 10: p = {report['p']:.4f} "
              f"({'below' if report['p'] < R.ALPHA else 'NOT below'} R2's bar of {R.ALPHA})"]
    lines += [f"   {k}: " + ", ".join(f"{a} {b}" for a, b in v.items()) for k, v in report["described"].items()]
    e = report["effect"]
    for view in e["views"]:
        b, d = e["views"][view]["bias"]["on"], e["views"][view]
        lines.append(f"   {view}: bias with the spot on: W alone {b['alone']:+.4f}, W + Wr {b['joined']:+.4f}, W + shuffled Wr {b['shuffled']:+.4f}; "
                     f"D of the join {d['joined']['D'][0]:+.4f} [{d['joined']['D'][1]:+.4f}, {d['joined']['D'][2]:+.4f}] "
                     f"(W + Rr in the test: {report['test_effect'][view]['joined']['D'][0]:+.4f})")
        g = report["joins"][view]["gap"]
        lines.append(f"      bias of W + Wr minus bias of W + Rr, fit by fit: {g[0]:+.4f} [{g[1]:+.4f}, {g[2]:+.4f}]")
    return "\n".join(lines)


def read(workers, stand_in=None, tasks=100):
    import effect302 as E
    import tally as T

    source, stage = stand_in or ARM, S
    if stand_in:
        stage = S / "smoke" / f"wr_{stand_in}"
        stage.mkdir(parents=True, exist_ok=True)
        if not (stage / "bundles").exists():
            (stage / "bundles").symlink_to(S / "bundles")
    test = json.loads((S / "run" / "scores.json").read_text())
    jobs, pairs, done, unfinished, mine, whole = [], [], [], [], {}, {}
    for seed in SEEDS:
        name, w = R.run_name("a", source, seed), R.run_name("a", "w", seed)
        text, bundle = S6.log_text(name), stage / "bundles" / f"{name}.npz"
        if not (S6.finished(text) and bundle.exists()):
            unfinished.append(name)
            continue
        done.append((source, name))
        pairs.append(S6.losses(text))
        mine[seed], whole[seed] = bundle, stage / "bundles" / f"{w}.npz"
        for label, path in ((f"{ARM}_s{seed}", bundle), (f"f{ARM}_s{seed}", stage / "bundles" / f"{name}.floor.npz"),
                            (f"v{ARM}_s{seed}", R.derived(stage, name, "value")), (f"j{ARM}_s{seed}", R.derived(stage, w, "join", name))):
            jobs.append((label, label.rsplit("_s", 1)[0], str(path.relative_to(ROOT))))
    if unfinished:
        raise SystemExit(f"{len(unfinished)} of {len(SEEDS)} runs are not finished or have no bundle: " + ", ".join(unfinished))
    e10 = json.loads((D / "causal" / "stage277" / "a10.json").read_text())
    jobs += [(f"g_{label}", "g", row["path"]) for label, row in e10.items() if label.startswith("e10_")]
    with ProcessPoolExecutor(workers) as pool:
        rows = dict(pool.map(T.one, jobs))
    names = rows[f"{ARM}_s{SEEDS[0]}"]["names"]
    if names[3] != "spot" or len(names) != 8:
        raise SystemExit(f"the bundles' factors are {names}: not this stage's eight")
    group = {kind: [rows[f"{kind}{ARM}_s{s}"] for s in SEEDS] for kind in ("", "f", "v", "j")}
    reference = [row for label, row in rows.items() if label.startswith("g_")]
    gates = {"bank and pilot": {"passes": bool(test["gates"]["bank"]["passes"] and test["gates"]["pilot"]["passes"]), "note": "as in the test's read"},
             "C": R.gate_c("a", done),
             "T": {"passes": len(done) == len(SEEDS), "note": f"{len(done)} of {len(SEEDS)} runs end in DONE after step {S6.STEPS}"},
             "G": {"passes": len(reference) == 10 and all(row["complete"] for row in reference),
                   "note": f"stage 277's E10 codes read complete in {sum(row['complete'] for row in reference)} of {len(reference)}"}}
    held, rr = S6.held_count(group[""], names, "spot"), test["report"]["R1"]["rr"]["held"]
    control = S6.control(group[""], names, pairs)
    report = {"held": held, "word": S6.word(held) if control["passes"] else R.UNTRAINED, "control": control, "rr_held": rr, "p": S6.fisher(rr, held),
              "arm": {"complete": int(sum(row["complete"] for row in group[""])), "parts": S6.describe(group[""], names),
                      "untrained": S6.describe(group["f"], names)}}
    report["reading"] = reading(held, control["passes"]) if all(c["passes"] for c in gates.values()) else "not read: a gate fails"
    value = [S6.lower(row, names.index("spot")) for row in group["v"]]
    report["described"] = {
        "the spot's value": {"median read": f"{np.median(value):.2f}", "codes at .40 or more": int(sum(v >= R.HOLD for v in value))},
        "W joined with Wr's code": {"complete": int(sum(row["complete"] for row in group["j"])), "the spot held": S6.held_count(group["j"], names, "spot")}}
    folder = stage / "run" / "wr"
    report["effect"] = E.run(whole, mine, folder, workers, tasks)
    report["test_effect"] = test["report"]["effect"]["views"]
    report["joins"] = joins_compared(fits(folder / "effect_fits.csv"), fits(S / "run" / "effect_fits.csv"), tasks)
    apart = max(v["alone_differs_by"] for v in report["joins"].values())
    if apart > 1e-9:
        raise SystemExit(f"the W-alone fits differ from the test's by up to {apart:.1e}: not the same tasks or codes")
    (stage / "run" / "scores_wr.json").write_text(json.dumps({"rows": rows, "report": report, "gates": gates}, indent=1) + "\n")
    text = show(report, names, gates, stand_in, tasks)
    (stage / "run" / "read_wr.txt").write_text(text + "\n")
    print(text)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=("read",))
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--stand-in", choices=("w", "rr"))
    p.add_argument("--tasks", type=int, default=100, help="the effect task's draws (fewer only with --stand-in)")
    a = p.parse_args()
    if a.tasks != 100 and not a.stand_in:
        raise SystemExit("the effect task uses stage 298's 100 tasks")
    read(a.workers, a.stand_in, a.tasks)


if __name__ == "__main__":
    main()

"""Stage 326's read of the long runs (NOTES.md, "The training length changed", 23 Dec 12:05; rules as functions in rules326.py). What does
not depend on the length comes from score326.py, which read the pilot at 40%. From the repository root:

    python causal/stage326/scorelong326.py pilot s326a20 early     the pilot at step 20,000: too strong, or go on -> pilot/20/early.txt
    python causal/stage326/scorelong326.py pilot s326a20 end       the pilot's rule -> pilot/20/read.txt
    python causal/stage326/scorelong326.py reads s326a20           every code's own parts, on the GPU -> run/reads.json (kept if there)
    python causal/stage326/scorelong326.py verdict s326a20         the gates, the rules, the estimate -> run/read.txt, run/scores.json

--folder F reads F/bundles and writes to F/run instead (a rehearsal on stand-in codes: the gates on scans, regions and runs are then not
read, and the text says so). Codes: codes326.py's files NAME.s20000.npz ... and NAME.floor.npz."""

import argparse
import hashlib
import json
import re
import statistics
from pathlib import Path

import numpy as np

import score326 as Q
import rules326 as R

HERE, D, ROOT = Q.HERE, Q.D, Q.ROOT
STEPS, TRAINER = 50000, "74919e5963e4"
READ_AT = (20000, 40000, 50000)
MAY_DIFFER = Q.S6.MAY_DIFFER | {"steps", "resume_every"}
PILOT = range(16, 21)
FIVE = Q.SEEDS["regions"]
PAIR = ["g01", "g09"]  # the regions that contain the spot; the first part trains them with both kinds of batches
WITH = {k: list(Q.REGIONS) for k in R.KINDS}  # kind of batches -> the regions trained with it (set_regions)


def run_name(bank, kind, units, seed):
    return f"{Q.P}_{bank}{'_nb1999' if kind == 'random' else ''}_codebatch_predict0_c{units}_50k_s{seed}"


def set_regions(tag, folder):
    """A kind of batches that the first part ruled out was trained in g01 and g09 only (NOTES.md, 24 Dec); without its file: all 16."""
    first = folder / "run" / f"first_{tag}.json"
    out = json.loads(first.read_text())["ruled out"] if first.exists() else {}
    WITH.update({k: list(PAIR if out.get(k) else Q.REGIONS) for k in R.KINDS})


def region_runs(tag, kind, seed):
    return [run_name(f"{tag}_{g}", kind, Q.UNITS["regions"], seed) for g in WITH[kind]]


def all_runs(tag):
    """Every run of the test: name -> (arm, kind, seed, bank)."""
    out = {}
    for kind in R.KINDS:
        for arm in ("whole", "wide"):
            out |= {run_name(tag, kind, Q.UNITS[arm], s): (arm, kind, s, tag) for s in Q.SEEDS[arm]}
        for s in FIVE:
            out |= {n: ("regions", kind, s, f"{tag}_{g}") for n, g in zip(region_runs(tag, kind, s), WITH[kind])}
    return out


class Codes:
    """The codes at a step (0: the untrained start), checked: the run, the step, the same people, the width, finite."""

    def __init__(self, folder, own, names):
        self.folder, self.own, self.kept = Path(folder), own[:, [i for i, n in enumerate(names) if n != "spot"]].astype(np.float32), {}

    def __call__(self, name, step):
        key = f"{name}.s{step:05d}" if step else f"{name}.floor"
        if key not in self.kept:
            with np.load(self.folder / f"{key}.npz", allow_pickle=True) as b:
                meta, codes = json.loads(str(b["meta"])), [b[f"emb_view{v}"].astype(np.float64) for v in (1, 2)]
                same = np.array_equal(b["z_own"], self.own)
            units = int(name.split("_c")[-1].split("_")[0])
            if Path(meta["source_run"]).name != name or meta["untrained"] != (step == 0) or meta["step"] != step:
                raise SystemExit(f"{key}: the file says {meta['source_run']}, untrained {meta['untrained']}, step {meta['step']}")
            if not same or any(c.shape != (1000, units) or not np.isfinite(c).all() for c in codes):
                raise SystemExit(f"{key}: other people, another width or a code that is not finite")
            self.kept[key] = codes
        return self.kept[key]


def wanted(tag):
    """label -> (the runs whose codes stand side by side, the step (0: untrained), each network's units)."""
    out, eights = {}, {k: [8] * len(WITH[k]) for k in R.KINDS}
    for step in READ_AT:
        for kind in R.KINDS:
            for s in Q.SEEDS["whole"]:
                out[f"whole {kind} s{s} @{step}"] = [run_name(tag, kind, 11, s)], step, [11]
            for s in FIVE:
                wide, regions = [run_name(tag, kind, 128, s)], region_runs(tag, kind, s)
                out[f"wide {kind} s{s} one kernel @{step}"] = wide, step, [128]
                out[f"wide {kind} s{s} blocks @{step}"] = wide, step, Q.EIGHT
                out[f"regions {kind} s{s} @{step}"] = regions, step, eights[kind]
                if step in R.LENGTHS:
                    out[f"whole and regions {kind} s{s} @{step}"] = [run_name(tag, "alike", 11, s)] + regions, step, [11] + eights[kind]
                    for g, n in zip(WITH[kind], regions):
                        out[f"{g} {kind} s{s} @{step}"] = [n], step, [8]
            if step in R.LENGTHS:
                out[f"ten whole {kind} @{step}"] = [run_name(tag, kind, 11, s) for s in Q.SEEDS["whole"]], step, [11] * 10
        if step in R.LENGTHS:
            for s in FIVE:
                out[f"both regions s{s} @{step}"] = region_runs(tag, "alike", s) + region_runs(tag, "random", s), step, eights["alike"] + eights["random"]
    for kind in R.KINDS:
        for s in FIVE:
            out[f"untrained wide {kind} s{s} one kernel"] = [run_name(tag, kind, 128, s)], 0, [128]
            out[f"untrained wide {kind} s{s} blocks"] = [run_name(tag, kind, 128, s)], 0, Q.EIGHT
            out[f"untrained regions {kind} s{s}"] = region_runs(tag, kind, s), 0, eights[kind]
    return out


def losses(text, end=STEPS):
    """(the training InfoNCE at step 50, at the last step), from the trainer's log lines; None where a line is missing."""
    found = {int(a): float(b) for a, b in re.findall(r"^step\s+(\d+) global ([0-9.eE+-]+) ", text, re.M)}
    return found.get(50), found.get(end)


def finished(text):
    lines = text.strip().splitlines()
    return bool(lines) and lines[-1].strip() == "DONE" and any(line.startswith(f"step {STEPS} code") for line in lines)


def settings(bank, kind, units, seed):
    return Q.settings(bank, kind, units, seed) | {"steps": str(STEPS), "resume_every": "1000", "every": "2000"}


def run_gate(want, done=True):
    """want: run -> its own settings. The trainer (stage 301's copy), each run's other arguments against stage 277's E run, and the end."""
    problems = []
    if hashlib.sha256((HERE.parent / "stage301" / "warm.py").read_bytes()).hexdigest()[:12] != TRAINER:
        problems.append("stage 301's warm.py changed")
    reference = json.loads((D / "runs" / Q.S6.REFERENCE / "report.json").read_text())["args"]
    for n, own in want.items():
        report, text = next((p for p in (D / "runs" / n / "report.json", SLOW / n / "report.json") if p.exists()), None), Q.S6.log_text(n)
        if report is None or (done and not finished(text)):
            problems.append(f"{n}: not finished")
            continue
        args = json.loads(report.read_text())["args"]
        differ = sorted(k for k in set(args) | set(reference) if args.get(k) != reference.get(k) and k not in MAY_DIFFER)
        differ += [k for k, v in own.items() if args.get(k) != v]
        if TRAINER not in (text.splitlines() or [""])[0]:
            differ.append("the trainer named in the log")
        if differ:
            problems.append(f"{n}: other arguments ({', '.join(differ)})")
    return problems


SLOW = Path("/data/natalia/synthetic_banks/stage326/runs")  # the PC's runs lie here; D/runs links to the finished ones
lower = Q.lower
spell = lambda x: " ".join(f"{v:.2f}" for v in x)


def pilot(tag, when):
    out = HERE / "pilot" / tag.removeprefix("s326a")
    out.mkdir(parents=True, exist_ok=True)
    names, own, _ = Q.people(D / f"bank_causal_nofield_fixedpos_{tag}")
    runs, codes = {s: run_name(tag, "alike", 11, s) for s in PILOT}, Codes(HERE / "bundles", own, names)
    problems = run_gate({n: settings(tag, "alike", 11, s) for s, n in runs.items()}, done=when == "end")
    steps = (10000, 20000) if when == "early" else (10000, 20000, 30000, 40000, 50000)
    reads = Q.read_all({f"s{s} @{k}": ([n], k, [11]) for k in (0, *steps) for s, n in runs.items()}, codes, own, out / "reads.json")
    cell = lambda f, k: [lower(reads, f"s{s} @{k}", names.index(f)) for s in PILOT]
    held = lambda f, k: sum(x >= R.HOLD for x in cell(f, k))
    lines = [f"Stage 326, the pilot below 40%, {'at step 20,000' if when == 'early' else 'at its end'}: E's network, whole brain, 11 units, look-alike batches, "
             f"seeds 16-20, on {tag} (a read: own-part R2, lower of T1 and FLAIR; held: {R.HOLD:g} or more)",
             f"  runs: {'pass' if not problems else 'FAIL'}: {'; '.join(problems) or 'the right trainer and arguments' + (', 50,000 steps' if when == 'end' else '')}"]
    if when == "early":
        word = R.pilot_early(held("sulcal", 20000)) if not problems else "not read: a gate fails"
    else:
        pairs = [losses(Q.S6.log_text(n)) for n in runs.values()]
        slow = sum(a is None or b is None or b > R.LOSS * a for a, b in pairs)
        lines.append(f"  loss at the end over loss at step 50 (bar {R.LOSS:g}): " + " ".join(f"{b / a:.2f}" for a, b in pairs if a and b) + (f"; {slow} FAIL" if slow else ""))
        words = {}
        for f in Q.FEATURES:
            counts = {k: held(f, k) for k in R.LENGTHS}
            words[f] = R.missed(counts, R.climbing(cell(f, R.LATE), cell(f, STEPS)))
            lines.append(f"  {Q.FEATURES[f]}: held in {counts[20000]} of 5 at 20,000 steps, {counts[50000]} of 5 at 50,000 ({R.best_length(counts):,} counts); median "
                         f"{statistics.median(cell(f, R.LATE)):.2f} at 40,000, {statistics.median(cell(f, STEPS)):.2f} at 50,000: {words[f]}")
        ok, word = R.pilot_end(words["sulcal"], words["spot"]) if not problems and not slow else (False, "not read: a gate fails")
        lines.append(f"  THE TEST MAY START: {'yes' if ok else 'no'}")
    lines.append(f"  THE PILOT'S RULE: {word}")
    lines.append("  every own part over training, median of the five codes (codes that hold it); step 0 is the untrained network")
    for f in names:
        lines.append(f"    {f:10s}" + "   ".join(f"{k // 1000}k {statistics.median(cell(f, k)):.2f} ({held(f, k)})" for k in (0, *steps)))
    for f in Q.FEATURES:
        lines += [f"    {f} s{s}: " + spell(lower(reads, f"s{s} @{k}", names.index(f)) for k in (0, *steps)) for s in PILOT]
    (out / ("early.txt" if when == "early" else "read.txt")).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def gates(tag):
    """What must hold before a rule is read. Returns gate -> (passes, note)."""
    out, runs = {}, all_runs(tag)
    scans = json.loads((HERE / "gates" / tag / "gates.json").read_text())
    out["scans"] = scans["passes"], f"gates/{tag}/gates.txt"
    log = (HERE / "logs" / f"banks_{tag}.log").read_text()
    bad = [g for g in Q.REGIONS if f" {g}: cut (the gate passes), copied, checksums equal" not in log or not (HERE / "banks" / f"manifest_{tag}_{g}.json").exists()]
    out["regions"] = not bad, "each region's scans equal the full ones inside and are zero outside" if not bad else f"not shown for {bad}"
    problems = run_gate({n: settings(bank, kind, Q.UNITS[arm], s) for n, (arm, kind, s, bank) in runs.items()})
    out["runs"] = not problems, f"{len(runs)} runs, stage 301's copy of the trainer, the right arguments, 50,000 steps" if not problems else "; ".join(problems[:6]) + f" ({len(problems)} in all)"
    now, then = (HERE / "run" / "known_now.txt"), [x for f in ("w", "wr", "rn", "rr", "a", "b") for p in [HERE / "sizing" / f"known_{f}.txt"] if p.exists() for x in p.read_text().splitlines() if x.strip()]
    lines = set(now.read_text().splitlines()) if now.exists() else set()
    out["the reader"] = len(then) == 4 and set(then) <= lines, "stage 302's 40 codes read as before"
    return out


def verdict(tag, folder, workers, tasks):
    import effect326 as F
    import test302 as T302

    rehearsal = folder != HERE
    names, own, value = Q.people(D / f"bank_causal_nofield_fixedpos_{tag}")
    codes = Codes(folder / "bundles", own, names)
    reads = json.loads((folder / "run" / "reads.json").read_text())
    missing = [k for k in wanted(tag) if k not in reads]
    if missing:
        raise SystemExit(f"{len(missing)} reads are missing: {missing[:3]}")

    def cells(arm, i):
        """steps -> kind of batches -> every code's read of factor i (the wide codes: the better of their two readings)."""
        labels = {"whole": lambda k, s: [f"whole {k} s{s}"], "regions": lambda k, s: [f"regions {k} s{s}"], "wide": lambda k, s: [f"wide {k} s{s} {how}" for how in ("one kernel", "blocks")]}[arm]
        return {step: {k: [max(lower(reads, f"{x} @{step}", i) for x in labels(k, s)) for s in Q.SEEDS[arm]] for k in R.KINDS} for step in READ_AT}

    def judge(arm, i, kinds=R.KINDS):
        """kind -> (codes that hold factor i at the length that counts, that length, climbing?, the reads by step)."""
        c = cells(arm, i)
        out = {}
        for k in kinds:
            counts = {step: sum(x >= R.HOLD for x in c[step][k]) for step in R.LENGTHS}
            best = R.best_length(counts)
            out[k] = {"held": counts[best], "steps": best, "climbing": R.climbing(c[R.LATE][k], c[STEPS][k]), "counts": counts, "reads": {step: c[step][k] for step in READ_AT}}
        return out

    held, up = (lambda j: {k: v["held"] for k, v in j.items()}), (lambda j: {k: v["climbing"] for k, v in j.items()})
    if rehearsal:
        checks, live, worked = {}, list(R.KINDS), None
    else:
        checks = gates(tag)
        pairs = {k: [(n, *losses(Q.S6.log_text(n))) for n, (_, kind, _, _) in all_runs(tag).items() if kind == k] for k in R.KINDS}
        worked = R.trained(pairs, held(judge("regions", names.index("brain"))))
        live = [k for k in R.KINDS if worked[k]["passes"]]
    lines = [f"Stage 326, the test on {tag}, 50,000 steps (a read: own-part R2, lower of T1 and FLAIR; held: {R.HOLD:g} or more)"]
    if rehearsal:
        lines.append(f"REHEARSAL on the codes in {folder}: nothing here is a result")
    lines += [f"gate, {k}: {'passes' if ok else 'FAILS'}: {note}" for k, (ok, note) in checks.items()]
    if worked:
        lines += [f"gate, training worked, {k} batches: {'passes' if c['passes'] else 'FAILS: this kind takes no part'}: {c['runs']} runs, loss at the end at most {c['highest']:.2f} of "
                  f"step 50's (bar {R.LOSS:g}); brain size held in {c['brain']} of 5 regional codes" + (f"; too high in {c['slow']}" if c["slow"] else "") for k, c in worked.items()]
    readable = all(ok for ok, _ in checks.values())
    report, words, kinds = {"gates": checks, "trained": worked, "features": {}}, {}, {}
    short = [k for k in R.KINDS if len(WITH[k]) < 16]
    if short:
        lines.append(f"  {short[0]} batches: ruled out for the spot by the first part, so trained in g01 and g09 only; their two regions stand for them below")
    show = lambda j: [f"     {k:6s} {v['held']} of {len(v['reads'][STEPS])} at {v['steps']:,} steps" + (", still climbing" if v["climbing"] else "") + "; reads at " + "; ".join(
        f"{step // 1000}k {spell(v['reads'][step])}" for step in R.LENGTHS) + f"; median at 40k {statistics.median(v['reads'][R.LATE]):.2f}, 50k {statistics.median(v['reads'][STEPS]):.2f}" for k, v in j.items()]
    for f, label in Q.FEATURES.items():
        i = names.index(f)
        whole, wide, every = judge("whole", i), judge("wide", i), judge("regions", i)
        region = {k: v for k, v in every.items() if k in live}
        floors = {arm: max(lower(reads, k, i) for k in reads if k.startswith(f"untrained {arm}")) for arm in ("wide", "regions")}
        kinds[f] = R.better(held(region)) if region else "alike"
        step = every[kinds[f]]["steps"]
        effect = F.run(value, i, {(s, v): (codes(run_name(tag, "alike", 11, s), step)[n], [codes(r, step)[n] for r in region_runs(tag, kinds[f], s)])
                                  for s in FIVE for n, v in enumerate(("T1", "FLAIR"))}, folder / "run" / f, workers, tasks)
        word = T302.r3_word(effect)
        climbs = {"whole": up(whole), "regions": up(region), "wide": up(wide)}
        words[f] = R.feature(held(whole), held(region), held(wide), max(floors.values()), word, climbs) if readable else {"rule 1": "not read: a gate fails", "counts as given back": None, "rule 2": "", "rule 3": "", "rule 4": ""}
        report["features"][f] = {"whole": whole, "regions": every, "wide": wide, "untrained": floors, "kind": kinds[f], "steps of the estimate": step, "effect": effect, "words": words[f], "estimate alone": word}
        lines += ["", f"== {label}", f"  rule 1, whole brain, 11 units: {words[f]['rule 1']}", *show(whole), f"  rule 2, 16 regions: {words[f]['rule 2']}", *show(every),
                  f"  rule 3, whole brain, 128 units, the better reading: {words[f]['rule 3']}", *show(wide),
                  f"     untrained codes, the highest: regions {floors['regions']:.2f}, wide {floors['wide']:.2f} (must stay below {R.HOLD:g})",
                  f"  rule 4, the estimate, codes at {step:,} steps, the regions trained on {kinds[f]} batches: {words[f]['rule 4']}" + ("" if words[f]["rule 4"] == word else f" (its numbers alone say: {word})")]
        for v, c in effect["views"].items():
            b, d = c["bias"]["on"], c["joined"]["D"]
            lines.append(f"     {v}: bias with the whole-brain code {b['alone']:+.3f}, with the regions beside it {b['joined']:+.3f}, with their people shuffled {b['shuffled']:+.3f}, with the true "
                         f"feature {b['given']:+.3f}; removed of this feature's own bias {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}], shuffled {c['shuffled']['D'][0]:+.3f} [{c['shuffled']['D'][1]:+.3f}, {c['shuffled']['D'][2]:+.3f}]")
        true = effect["true factors, all eight confound"]
        lines.append(f"     stage 298's check on the true factors: { {True: 'passes', False: 'FAILS', None: 'not read (fewer than 100 tasks)'}[effect['gate']['passes']] }; bias with all eight true factors {true['eight']:+.3f}, without this one {true['seven']:+.3f}")
    report["answer"] = R.answer(words["spot"], words["sulcal"], kinds) if readable else "not read: a gate fails"
    lines += ["", f"THE ANSWER: {report['answer']}", "", "Described, no verdict:"]
    complete = lambda labels: sum(all(lower(reads, x, k) >= R.HOLD for k in range(len(names))) for x in labels)
    sets = {"whole brain, look-alike": lambda s: f"whole alike s{s}", "whole brain, random": lambda s: f"whole random s{s}",
            **{f"{len(WITH[k])} regions, {k}": (lambda s, k=k: f"regions {k} s{s}") for k in R.KINDS}, **{f"whole brain and {len(WITH[k])} regions, {k}": (lambda s, k=k: f"whole and regions {k} s{s}") for k in R.KINDS},
            "regions, both kinds side by side": lambda s: f"both regions s{s}", **{f"128 units, {k}, {how}": (lambda s, k=k, how=how: f"wide {k} s{s} {how}") for k in R.KINDS for how in ("one kernel", "blocks")},
            **{f"ten whole-brain networks, {k}": (lambda s, k=k: f"ten whole {k}") for k in R.KINDS}}
    for step in R.LENGTHS:
        lines.append(f"  at {step:,} steps: how many codes hold all eight own parts, and each part's median read ({', '.join(names)})")
        for label, name in sets.items():
            labels = sorted({f"{name(s)} @{step}" for s in FIVE})
            lines.append(f"    {label:40s} {complete(labels)} of {len(labels)}   " + spell(statistics.median(lower(reads, x, k) for x in labels) for k in range(len(names))))
    for f, label in Q.FEATURES.items():
        i = names.index(f)
        report["features"][f]["one region"] = {}
        for step in R.LENGTHS:
            cell = {g: [sum(lower(reads, f"{g} {k} s{s} @{step}", i) >= R.HOLD for s in FIVE) if g in WITH[k] else "-" for k in R.KINDS] for g in Q.REGIONS}
            report["features"][f]["one region"][step] = cell
            lines.append(f"  one region at a time, {label}, {step // 1000}k: of five codes, how many hold it (look-alike/random): " + " ".join(f"{g} {a}/{b}" for g, (a, b) in cell.items()))
    out = folder / "run"
    (out / "scores.json").write_text(json.dumps(report, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x)) + "\n")
    (out / "read.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=("pilot", "reads", "verdict"))
    p.add_argument("tag", help="the scans: s326a20, s326a10 or s326a40")
    p.add_argument("when", nargs="?", choices=("early", "end"), help="pilot: at step 20,000 or at its end")
    p.add_argument("--folder", type=Path, default=HERE)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--tasks", type=int, default=100, help="rule 4's simulated studies (fewer only in a rehearsal)")
    a = p.parse_args()
    if a.step != "pilot":
        set_regions(a.tag, a.folder.resolve())
    if a.step == "pilot":
        if a.when is None:
            raise SystemExit("pilot needs early or end")
        pilot(a.tag, a.when)
    elif a.step == "reads":
        names, own, _ = Q.people(D / f"bank_causal_nofield_fixedpos_{a.tag}")
        (a.folder / "run").mkdir(parents=True, exist_ok=True)
        Q.read_all(wanted(a.tag), Codes(a.folder / "bundles", own, names), own, a.folder / "run" / "reads.json")
    else:
        if a.tasks != 100 and a.folder.resolve() == HERE:
            raise SystemExit("rule 4 uses stage 298's 100 tasks")
        verdict(a.tag, a.folder.resolve(), a.workers, a.tasks)

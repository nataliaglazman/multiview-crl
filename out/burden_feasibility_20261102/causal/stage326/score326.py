"""Stage 326's read (rules in causal/stage326/NOTES.md; as functions in rules326.py). From the repository root:

    python causal/stage326/score326.py pilot 40          the pilot's five codes on stage 295's scans -> pilot/40/read.txt
    python causal/stage326/score326.py reads s326a40     every code's own parts, on the GPU -> run/reads.json (what is there is kept)
    python causal/stage326/score326.py verdict s326a40   the gates, the rules and the estimate -> run/read.txt, run/scores.json

--folder F reads F/bundles and writes to F/run instead (for a rehearsal on stand-in codes: the gates on scans, regions and runs are
then not read, and the text says so). A code is read by read326.py: one kernel for each network's units."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]
ROOT = D.parents[1]
sys.path[:0] = [str(HERE), str(HERE.parent / "stage302"), str(HERE.parent / "stage296"), str(D)]
import rules326 as R  # noqa: E402
import score296 as S6  # noqa: E402  (its log readers, its reference run and what may differ from it)

P = "ssl_aeenc_scanonly_t104_causal_nofield_fixedpos"
REGIONS = [f"g{k:02d}" for k in range(16)]
NEIGHBOURS = {"alike": 31, "random": 1999}
UNITS = {"whole": 11, "wide": 128, "regions": 8}
SEEDS = {"whole": range(6, 16), "wide": range(6, 11), "regions": range(6, 11)}
FEATURES = {"spot": "the spot", "sulcal": "sulcal width"}
EIGHT = [8] * 16


def run_name(bank, kind, units, seed):
    return f"{P}_{bank}{'_nb1999' if kind == 'random' else ''}_codebatch_predict0_c{units}_20k_s{seed}"


def region_runs(tag, kind, seed):
    return [run_name(f"{tag}_{g}", kind, UNITS["regions"], seed) for g in REGIONS]


def all_runs(tag):
    """Every run of the test: name -> (arm, kind, seed, bank)."""
    out = {}
    for kind in R.KINDS:
        for arm in ("whole", "wide"):
            out |= {run_name(tag, kind, UNITS[arm], s): (arm, kind, s, tag) for s in SEEDS[arm]}
        for s in SEEDS["regions"]:
            out |= {n: ("regions", kind, s, f"{tag}_{g}") for n, g in zip(region_runs(tag, kind, s), REGIONS)}
    return out


def people(bank, eight=True):
    """The test people: the factors' names, own parts and values (the spot's own part is latent column 3)."""
    import causal_bundle as C
    import spot302 as S2

    C.B.CAUSAL_FACTORS = {k: v for k, v in S2.FACTORS8.items() if eight or v != "spot"}
    columns, names = list(C.B.CAUSAL_FACTORS), list(C.B.CAUSAL_FACTORS.values())
    zc = np.load(Path(bank) / "test_zc.npy").astype(np.float64)
    own, value = C.own_noise(zc, str(bank), columns), zc[:, columns].copy()
    if eight:
        value[:, names.index("spot")] = S2.value(zc)
        assert abs(np.corrcoef(own[:, names.index("spot")], zc[:, S2.DIM])[0, 1]) > 0.999999
    return names, np.asarray(own, dtype=np.float64), value


class Codes:
    """The bundles' codes (stage 277's bundle277.py wrote them), checked: the run, the step, trained or not, the same people."""

    def __init__(self, folder, own, names):
        self.folder, self.own, self.kept = Path(folder), own[:, [i for i, n in enumerate(names) if n != "spot"]].astype(np.float32), {}

    def __call__(self, name, untrained=False):
        key = f"{name}{'.floor' if untrained else ''}"
        if key not in self.kept:
            with np.load(self.folder / f"{key}.npz", allow_pickle=True) as b:
                meta, codes = json.loads(str(b["meta"])), [b[f"emb_view{v}"].astype(np.float64) for v in (1, 2)]
                same = np.array_equal(b["z_own"], self.own)
            units = int(name.split("_c")[-1].split("_")[0])
            if Path(meta["source_run"]).name != name or meta["untrained"] != untrained or meta["step"] != (0 if untrained else 20000):
                raise SystemExit(f"{key}: the bundle says {meta['source_run']}, untrained {meta['untrained']}, step {meta['step']}")
            if not same or any(c.shape != (1000, units) or not np.isfinite(c).all() for c in codes):
                raise SystemExit(f"{key}: other people, another width or a code that is not finite")
            self.kept[key] = codes
        return self.kept[key]


def wanted(tag):
    """label -> (the runs whose codes stand side by side, untrained or not, each network's units)."""
    out = {}
    for kind in R.KINDS:
        for s in SEEDS["whole"]:
            out[f"whole {kind} s{s}"] = [run_name(tag, kind, 11, s)], False, [11]
        for s in SEEDS["wide"]:
            wide, regions = [run_name(tag, kind, 128, s)], region_runs(tag, kind, s)
            out[f"wide {kind} s{s} one kernel"] = wide, False, [128]
            out[f"wide {kind} s{s} blocks"] = wide, False, EIGHT
            out[f"regions {kind} s{s}"] = regions, False, EIGHT
            out[f"whole and regions {kind} s{s}"] = [run_name(tag, "alike", 11, s)] + regions, False, [11] + EIGHT
        out[f"ten whole {kind}"] = [run_name(tag, kind, 11, s) for s in SEEDS["whole"]], False, [11] * 10
    for s in SEEDS["regions"]:
        out[f"both regions s{s}"] = region_runs(tag, "alike", s) + region_runs(tag, "random", s), False, EIGHT * 2
        for kind in R.KINDS:
            out[f"untrained wide {kind} s{s} one kernel"] = [run_name(tag, kind, 128, s)], True, [128]
            out[f"untrained wide {kind} s{s} blocks"] = [run_name(tag, kind, 128, s)], True, EIGHT
            out[f"untrained regions {kind} s{s}"] = region_runs(tag, kind, s), True, EIGHT
    for kind in R.KINDS:
        for s in SEEDS["regions"]:
            for g, n in zip(REGIONS, region_runs(tag, kind, s)):
                out[f"{g} {kind} s{s}"] = [n], False, [8]
    return out


def read_all(jobs, codes, own, path):
    """Reads every job's two views (own-part R2 of each factor), adding to the file after each: label -> [T1, FLAIR]."""
    import read326 as K

    done = json.loads(path.read_text()) if path.exists() else {}
    start, new, same = time.time(), 0, {}
    for label, (runs, untrained, widths) in jobs.items():
        if label in done:
            continue
        views = [np.hstack([codes(n, untrained)[v] for n in runs]) for v in (0, 1)]
        key = str(widths) + hashlib.sha256(views[0].tobytes() + views[1].tobytes()).hexdigest()  # a seed's start is the same for both kinds
        if key not in same:
            same[key] = [K.read_gpu(x, own, widths).tolist() for x in views]
        done[label] = same[key]
        new += 1
        if new % 20 == 0 or new == 1:
            print(f"{new} read, {time.time() - start:.0f} s", flush=True)
            path.write_text(json.dumps(done))
    path.write_text(json.dumps(done))
    return done


def run_gate(names, want):
    """The frozen trainer, each run's arguments against stage 277's E run, 20,000 steps to the end. want: name -> its own settings."""
    problems = []
    if hashlib.sha256((HERE.parent / "stage267" / "warm.py").read_bytes()).hexdigest()[:12] != S6.WARM_SHA:
        problems.append("warm.py changed")
    reference = json.loads((D / "runs" / S6.REFERENCE / "report.json").read_text())["args"]
    for n in names:
        report = D / "runs" / n / "report.json"
        if not report.exists() or not S6.finished(S6.log_text(n)):
            problems.append(f"{n}: not finished")
            continue
        args = json.loads(report.read_text())["args"]
        differ = sorted(k for k in set(args) | set(reference) if args.get(k) != reference.get(k) and k not in S6.MAY_DIFFER)
        differ += [k for k, v in want[n].items() if args.get(k) != v]
        if differ:
            problems.append(f"{n}: other arguments ({', '.join(differ)})")
    return problems


def settings(bank, kind, units, seed):
    return {"bank": f"{D.relative_to(ROOT)}/bank_causal_nofield_fixedpos_{bank}", "code_neighbours": str(NEIGHBOURS[kind]), "content_units": str(units), "seed": str(seed)}


def lower(reads, label, i):
    return min(reads[label][0][i], reads[label][1][i])


def pilot(dose):
    tag, out = f"s295a{dose}", HERE / "pilot" / str(dose)
    out.mkdir(parents=True, exist_ok=True)
    names, own, _ = people(D / f"bank_causal_nofield_fixedpos_{tag}", eight=False)
    seeds, codes = range(16, 21), Codes(HERE / "bundles", own, names)
    runs = {s: run_name(tag, "alike", 10, s) for s in seeds}
    problems = run_gate(runs.values(), {n: settings(tag, "alike", 10, s) for s, n in runs.items()})
    reads = read_all({f"{'untrained ' if u else ''}s{s}": ([n], u, [10]) for u in (False, True) for s, n in runs.items()}, codes, own, out / "reads.json")
    i = names.index("sulcal")
    count = R.held([(reads[f"s{s}"][0][i], reads[f"s{s}"][1][i]) for s in seeds])
    losses = [S6.losses(S6.log_text(n)) for n in runs.values()]
    slow = sum(a is None or b is None or b > R.LOSS * a for a, b in losses)
    fine = not problems and not slow
    lines = [f"Stage 326, the pilot: E's network, whole brain, 10 units, sulcal width at {dose}%, seeds 16-20",
             f"  runs: {'pass' if fine else 'FAIL'}: {'; '.join(problems) or 'the right trainer and arguments, 20,000 steps'}; loss at the end over loss at step 50: "
             + " ".join(f"{b / a:.2f}" for a, b in losses if a and b),
             f"  sulcal width's own part held in {count} of 5: " + ", ".join(f"s{s} {reads[f's{s}'][0][i]:.2f} / {reads[f's{s}'][1][i]:.2f}" for s in seeds) + "  (T1 / FLAIR)",
             f"  THE PILOT'S RULE: {R.pilot(count) if fine else 'not read: a gate fails'}"]
    for label, u in (("each own part, median of the lower view (codes that hold it)", ""), ("untrained", "untrained ")):
        cell = {n: [lower(reads, f"{u}s{s}", k) for s in seeds] for k, n in enumerate(names)}
        lines.append(f"  {label}: " + ", ".join(f"{n} {np.median(v):.2f} ({sum(x >= R.HOLD for x in v)})" for n, v in cell.items()))
    (out / "read.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def gates(tag, reads, names):
    """What must hold before a rule is read. Returns gate -> (passes, note)."""
    out, runs = {}, all_runs(tag)
    scans = json.loads((HERE / "gates" / tag / "gates.json").read_text())
    out["scans"] = scans["passes"], f"gates/{tag}/gates.txt"
    log = (HERE / "logs" / f"banks_{tag}.log").read_text()
    bad = [g for g in REGIONS if f" {g}: cut (the gate passes), copied, checksums equal" not in log or not (HERE / "banks" / f"manifest_{tag}_{g}.json").exists()]
    out["regions"] = not bad, "each region's scans equal the full ones inside and are zero outside" if not bad else f"not shown for {bad}"
    problems = run_gate(runs, {n: settings(bank, kind, UNITS[arm], s) for n, (arm, kind, s, bank) in runs.items()})
    out["runs"] = not problems, f"{len(runs)} runs, the frozen trainer, the right arguments, 20,000 steps" if not problems else "; ".join(problems[:6]) + f" ({len(problems)} in all)"
    now, then = (HERE / "run" / "known_now.txt"), [x for f in ("w", "wr", "rn", "rr", "a", "b") for p in [HERE / "sizing" / f"known_{f}.txt"] if p.exists() for x in p.read_text().splitlines() if x.strip()]
    lines = set(now.read_text().splitlines()) if now.exists() else set()
    out["the reader"] = len(then) == 4 and set(then) <= lines, "stage 302's 40 codes read as before"
    return out


def verdict(tag, folder, workers, tasks):
    import effect326 as F

    rehearsal = folder != HERE
    names, own, value = people(D / f"bank_causal_nofield_fixedpos_{tag}")
    codes = Codes(folder / "bundles", own, names)
    reads = json.loads((folder / "run" / "reads.json").read_text())
    missing = [k for k in wanted(tag) if k not in reads]
    if missing:
        raise SystemExit(f"{len(missing)} reads are missing: {missing[:3]}")
    brain = names.index("brain")
    regional = lambda i: {k: [lower(reads, f"regions {k} s{s}", i) for s in SEEDS["regions"]] for k in R.KINDS}
    count = lambda cells: {k: sum(x >= R.HOLD for x in v) for k, v in cells.items()}
    if rehearsal:
        checks, live = {}, list(R.KINDS)
        worked = None
    else:
        checks = gates(tag, reads, names)
        pairs = {k: [(n, *S6.losses(S6.log_text(n))) for n, (_, kind, _, _) in all_runs(tag).items() if kind == k] for k in R.KINDS}
        worked = R.trained(pairs, count(regional(brain)))
        live = [k for k in R.KINDS if worked[k]["passes"]]
    lines = [f"Stage 326, the test on {tag} (a read: own-part R2, lower of T1 and FLAIR; held: .40 or more)"]
    if rehearsal:
        lines.append(f"REHEARSAL on the codes in {folder}: nothing here is a result")
    lines += [f"gate, {k}: {'passes' if ok else 'FAILS'}: {note}" for k, (ok, note) in checks.items()]
    if worked:
        lines += [f"gate, training worked, {k} batches: {'passes' if c['passes'] else 'FAILS: this kind takes no part'}: {c['runs']} runs, loss at the end at most {c['highest']:.2f} of "
                  f"step 50's (bar {R.LOSS:g}); brain size held in {c['brain']} of 5 regional codes" + (f"; too high in {c['slow']}" if c["slow"] else "") for k, c in worked.items()]
    readable = all(ok for ok, _ in checks.values())
    report, words, kinds = {"gates": checks, "trained": worked, "features": {}}, {}, {}
    for f, label in FEATURES.items():
        i = names.index(f)
        whole = {k: [lower(reads, f"whole {k} s{s}", i) for s in SEEDS["whole"]] for k in R.KINDS}
        region = {k: v for k, v in regional(i).items() if k in live}
        wide = {k: [max(lower(reads, f"wide {k} s{s} {how}", i) for how in ("one kernel", "blocks")) for s in SEEDS["wide"]] for k in R.KINDS}
        floors = {"wide": max(lower(reads, k, i) for k in reads if k.startswith("untrained wide")), "regions": max(lower(reads, k, i) for k in reads if k.startswith("untrained regions"))}
        kinds[f] = R.better(count(region)) if region else "alike"
        effect = F.run(value, i, {(s, v): (codes(run_name(tag, "alike", 11, s))[n], [codes(r)[n] for r in region_runs(tag, kinds[f], s)])
                                  for s in SEEDS["regions"] for n, v in enumerate(("T1", "FLAIR"))}, folder / "run" / f, workers, tasks)
        import test302 as T302

        word = T302.r3_word(effect)
        words[f] = R.feature(count(whole), count(region), count(wide), max(floors.values()), word) if readable else {"rule 1": "not read: a gate fails", "counts as given back": None, "rule 2": "", "rule 3": "", "rule 4": ""}
        report["features"][f] = {"whole": whole, "regions": regional(i), "wide": wide, "untrained": floors, "kind": kinds[f], "effect": effect, "words": words[f], "estimate alone": word}
        show = lambda cells, n: "; ".join(f"{k} {sum(x >= R.HOLD for x in v)} of {n} ({' '.join(f'{x:.2f}' for x in v)})" for k, v in cells.items())
        lines += ["", f"== {label}", f"  rule 1, whole brain, 11 units: {show(whole, 10)}: {words[f]['rule 1']}", f"  rule 2, 16 regions: {show(regional(i), 5)}: {words[f]['rule 2']}",
                  f"  rule 3, whole brain, 128 units, the better reading: {show(wide, 5)}: {words[f]['rule 3']}",
                  f"     untrained codes, the highest: regions {floors['regions']:.2f}, wide {floors['wide']:.2f} (must stay below {R.HOLD:g})",
                  f"  rule 4, the estimate, with the regions trained on {kinds[f]} batches: {words[f]['rule 4']}" + ("" if words[f]["rule 4"] == word else f" (its numbers alone say: {word})")]
        for v, c in effect["views"].items():
            b, d = c["bias"]["on"], c["joined"]["D"]
            lines.append(f"     {v}: bias with the whole-brain code {b['alone']:+.3f}, with the regions beside it {b['joined']:+.3f}, with their people shuffled {b['shuffled']:+.3f}, with the true "
                         f"feature {b['given']:+.3f}; removed of this feature's own bias {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}], shuffled {c['shuffled']['D'][0]:+.3f} [{c['shuffled']['D'][1]:+.3f}, {c['shuffled']['D'][2]:+.3f}]")
        t = effect["true factors, all eight confound"]
        lines.append(f"     stage 298's check on the true factors: { {True: 'passes', False: 'FAILS', None: 'not read (fewer than 100 tasks)'}[effect['gate']['passes']] }; bias with all eight true factors {t['eight']:+.3f}, without this one {t['seven']:+.3f}")
    report["answer"] = R.answer(words["spot"], words["sulcal"], kinds) if readable else "not read: a gate fails"
    lines += ["", f"THE ANSWER: {report['answer']}", "", "Described, no verdict:"]
    complete = lambda labels: sum(all(lower(reads, x, k) >= R.HOLD for k in range(len(names))) for x in labels)
    five = SEEDS["regions"]
    sets = {"whole brain, look-alike": [f"whole alike s{s}" for s in five], "whole brain, random": [f"whole random s{s}" for s in five],
            **{f"16 regions, {k}": [f"regions {k} s{s}" for s in five] for k in R.KINDS}, **{f"whole brain and 16 regions, {k}": [f"whole and regions {k} s{s}" for s in five] for k in R.KINDS},
            "16 regions, both kinds side by side": [f"both regions s{s}" for s in five], **{f"128 units, {k}, {how}": [f"wide {k} s{s} {how}" for s in five] for k in R.KINDS for how in ("one kernel", "blocks")},
            **{f"ten whole-brain networks, {k}": [f"ten whole {k}"] for k in R.KINDS}}
    lines.append(f"  every code: how many hold all eight own parts, and each part's median read ({', '.join(names)})")
    for label, labels in sets.items():
        lines.append(f"    {label:40s} {complete(labels)} of {len(labels)}   " + " ".join(f"{np.median([lower(reads, x, k) for x in labels]):.2f}" for k in range(len(names))))
    lines.append("  one region at a time: of five codes, how many hold the feature (look-alike / random)")
    for f, label in FEATURES.items():
        i = names.index(f)
        cell = {g: [sum(lower(reads, f"{g} {k} s{s}", i) >= R.HOLD for s in five) for k in R.KINDS] for g in REGIONS}
        report["features"][f]["one region"] = cell
        lines.append(f"    {label:14s}" + " ".join(f"{g} {a}/{b}" for g, (a, b) in cell.items()))
    out = folder / "run"
    (out / "scores.json").write_text(json.dumps(report, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x)) + "\n")
    (out / "read.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=("pilot", "reads", "verdict"))
    p.add_argument("what", help="the pilot's strength (40, 20, 10) or the bank (s326a40)")
    p.add_argument("--folder", type=Path, default=HERE)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--tasks", type=int, default=100, help="rule 4's simulated studies (fewer only in a rehearsal)")
    a = p.parse_args()
    if a.step == "pilot":
        pilot(int(a.what))
    elif a.step == "reads":
        names, own, _ = people(D / f"bank_causal_nofield_fixedpos_{a.what}")
        (a.folder / "run").mkdir(parents=True, exist_ok=True)
        read_all(wanted(a.what), Codes(a.folder / "bundles", own, names), own, a.folder / "run" / "reads.json")
    else:
        if a.tasks != 100 and a.folder.resolve() == HERE:
            raise SystemExit("rule 4 uses stage 298's 100 tasks")
        verdict(a.what, a.folder.resolve(), a.workers, a.tasks)

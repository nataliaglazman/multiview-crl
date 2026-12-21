"""Stage 296's scoring on the PC (rules in causal/stage296/NOTES.md, written 21 Dec 15:11 before anything was built).

    python causal/stage296/score296.py read [--workers 6]

Reads every bundle run296.sh made (causal/stage296/bundles/) with stage 278's tally.py (stage 96's kernel readout,
per own part), then the gates, the control and rules R1-R3. Writes run/scores.json and run/read.txt. An arm is read
only when all ten of its runs are finished and bundled; the region arms may be missing (they train after the
whole-brain arms), and then the reading says whether they are to be trained. Run from the repository root.
"""

import argparse
import hashlib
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
sys.path.insert(0, str(D / "causal" / "stage278"))

P = "ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s283l"
ARMS = {  # arm -> (name stem, units, neighbours, bank)
    "w9": (f"{P}_codebatch_predict0_c9_20k", 9, 31, "bank_causal_nofield_fixedpos_s283l"),
    "w11": (f"{P}_codebatch_predict0_c11_20k", 11, 31, "bank_causal_nofield_fixedpos_s283l"),
    "rn": (f"{P}_g09_codebatch_predict0_c8_20k", 8, 31, "bank_causal_nofield_fixedpos_s283l_g09"),
    "rr": (f"{P}_g09_nb1999_codebatch_predict0_c8_20k", 8, 1999, "bank_causal_nofield_fixedpos_s283l_g09"),
}
WHOLE, REGION = ("w9", "w11"), ("rn", "rr")
SEEDS = tuple(range(6, 16))
STEPS = 20000
HOLD, LINE, GATE_S, ALPHA = 0.40, 0.13, 0.52, 0.025
NOT, SOME, LEARNED, UNTRAINED = "not learned", "learned in some seeds", "learned", "not trained"
WARM_SHA = "cee2a4d38d02"
REFERENCE = "ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_codebatch_predict0_c10_20k_s66"  # an E10 run of stage 277
MAY_DIFFER = {"bank", "content_units", "seed", "code_neighbours", "keep_checkpoints", "out"}
A = "a region learns a local feature that the whole-brain code does not learn at either width"
A2 = "the region learns it with random batches (one more arm: W11 with random batches)"
B = "the region learns it; so do two spare units"
C = "not a test on this bank: E's network learns the weak spot on the whole brain (the weaker spot's rule applies)"
DD = "the region does not learn it either"
MORE = "the region learns it more often than the whole brain with spare units"
UNDECIDED = "not decided"
TRAIN = "the region arms are to be trained (the whole brain does not read 'learned' at both widths)"


def run_name(arm, seed):
    return f"{ARMS[arm][0]}_s{seed}"


def log_text(name):
    path = D / "logs" / f"{name}.log"
    return path.read_bytes().replace(b"\0", b"").decode(errors="replace") if path.exists() else ""


def finished(text):
    """Gate T for one run: the log ends in DONE after its step-20,000 evaluation."""
    lines = text.strip().splitlines()
    return bool(lines) and lines[-1].strip() == "DONE" and any(l.startswith(f"step {STEPS} code") for l in lines)


def losses(text):
    """(the training InfoNCE at step 50, at step 20,000), from the trainer's log lines; None where a line is missing."""
    found = {int(m.group(1)): float(m.group(2)) for m in re.finditer(r"^step\s+(\d+) global ([0-9.eE+-]+) ", text, re.M)}
    return found.get(50), found.get(STEPS)


def word(held):
    return NOT if held <= 2 else (LEARNED if held >= 8 else SOME)


def held_count(rows, names, part):
    i = names.index(part)
    return int(sum(min(row["T1"]["r2"][i], row["FLAIR"]["r2"][i]) >= HOLD for row in rows))


def control(rows, names, loss_pairs):
    """A region arm trained: every run's loss at least halved, and brain's own part held in 8 or more of ten."""
    halved = [first is not None and last is not None and last <= 0.5 * first for first, last in loss_pairs]
    brain = held_count(rows, names, "brain")
    return {"loss_halved": int(sum(halved)), "runs": len(halved), "brain_held": brain,
            "passes": bool(all(halved) and brain >= 8)}


def fisher(region_held, whole_held, n=len(SEEDS)):
    from scipy.stats import fisher_exact

    return float(fisher_exact([[region_held, n - region_held], [whole_held, n - whole_held]], alternative="greater")[1])


def reading(words, controls, passes_r2):
    """Rule R3. words: arm -> R1's word, for the arms that have ten codes; controls: region arm -> passed;
    passes_r2: region arm -> beats W11 by R2."""
    if "w9" not in words or "w11" not in words:
        return "not read: a whole-brain arm has fewer than ten codes"
    w9, w11 = words["w9"], words["w11"]
    if w9 == LEARNED and w11 == LEARNED:
        return C
    region = [arm for arm in REGION if arm in words]
    if len(region) < len(REGION):
        return TRAIN
    live = {arm: words[arm] for arm in region if controls[arm]}
    if not live:
        return UNDECIDED + " (both region arms read 'not trained')"
    both_not = w9 == NOT and w11 == NOT
    if both_not and live.get("rn") == LEARNED:
        return A
    if both_not and live.get("rr") == LEARNED:
        return A2
    if w11 == LEARNED and LEARNED in live.values():
        return B
    if w11 != LEARNED and all(w == NOT for w in live.values()):
        return DD
    return MORE if any(passes_r2.get(arm) for arm in live) else UNDECIDED


def lower(row, i):
    return min(row["T1"]["r2"][i], row["FLAIR"]["r2"][i])


def describe(rows, names):
    """Per arm, described: each own part's median lower-view read and how many codes hold it."""
    out = {}
    for i, name in enumerate(names):
        reads = [lower(row, i) for row in rows]
        out[name] = {"median": float(np.median(reads)), "held": int(sum(v >= HOLD for v in reads)),
                     "above_line": int(sum(v >= LINE for v in reads)), "reads": [float(v) for v in sorted(reads)]}
    return out


def verdicts(rows, names, loss_pairs):
    """rows: label 'w9_s6' (trained), 'fw9_s6' (untrained twin) -> tally row; loss_pairs: arm -> its runs' losses.
    Returns R1-R3 and the described numbers."""
    groups = {}
    for label, row in rows.items():
        groups.setdefault(label.rsplit("_s", 1)[0], []).append(row)
    out = {"arms": {}, "R1": {}, "R2": {}, "control": {}, "incomplete_arms": []}
    words, controls, passes = {}, {}, {}
    for arm in ARMS:
        group = groups.get(arm, [])
        if len(group) < len(SEEDS):
            if group:
                out["incomplete_arms"].append(arm)
            continue
        held = held_count(group, names, "spot")
        words[arm] = word(held)
        out["R1"][arm] = {"held": held, "word": words[arm]}
        out["arms"][arm] = {"complete": int(sum(row["complete"] for row in group)), "parts": describe(group, names)}
        twins = groups.get("f" + arm, [])
        if twins:
            out["arms"][arm]["untrained"] = describe(twins, names)
        if arm in REGION:
            out["control"][arm] = control(group, names, loss_pairs.get(arm, []))
            controls[arm] = out["control"][arm]["passes"]
            if not controls[arm]:
                out["R1"][arm]["word"] = UNTRAINED
    if "w11" in words:
        for arm in REGION:
            if arm in words:
                p = fisher(out["R1"][arm]["held"], out["R1"]["w11"]["held"])
                passes[arm] = bool(controls[arm] and p < ALPHA)
                out["R2"][arm] = {"p": p, "passes": passes[arm]}
    out["R3"] = reading(words, controls, passes)
    return out


def show(report, names, gates):
    lines = ["Stage 296 (kernel readout, 1,000 test subjects; a read is the lower of the two views; held = .40 or more)", ""]
    for gate, cell in gates.items():
        lines.append(f"gate {gate}: {'passes' if cell['passes'] else 'FAILS'} ({cell['note']})")
    lines.append("")
    label = {"w9": "W9, whole brain, 9 units", "w11": "W11, whole brain, 11 units",
             "rn": "Rn, g09 only, 8 units, 31-neighbour batches", "rr": "Rr, g09 only, 8 units, random batches"}
    for arm, cell in report["arms"].items():
        r1 = report["R1"][arm]
        lines.append(f"== {label[arm]}: the spot's own part held in {r1['held']} of {len(SEEDS)}: {r1['word']}"
                     f" (complete by stage 96's rule: {cell['complete']})")
        lines.append("   median read  " + " ".join(f"{n[:5]} {cell['parts'][n]['median']:.2f}" for n in names))
        lines.append("   codes holding " + " ".join(f"{n[:5]} {cell['parts'][n]['held']}" for n in names))
        spot = cell["parts"]["spot"]
        lines.append(f"   the spot, each code: {' '.join(f'{v:.2f}' for v in spot['reads'])} "
                     f"(at stage 151's line of {LINE}: {spot['above_line']})")
        if "untrained" in cell:
            lines.append("   untrained    " + " ".join(f"{n[:5]} {cell['untrained'][n]['median']:.2f}" for n in names))
        if arm in report["control"]:
            c = report["control"][arm]
            lines.append(f"   control: the loss halved in {c['loss_halved']} of {c['runs']} runs, brain held in "
                         f"{c['brain_held']}: {'passes' if c['passes'] else 'FAILS (the arm reads not trained)'}")
    lines.append("")
    for arm, cell in report["R2"].items():
        lines.append(f"R2, {arm} against W11: p = {cell['p']:.4f}: {'passes' if cell['passes'] else 'does not pass'}")
    lines.append(f"R3: {report['R3']}")
    if report.get("join"):
        lines.append("")
        lines.append("Described, the join (a W9 code with the same seed's region block beside it; stage 96's rule):")
        for arm, cell in report["join"].items():
            lines.append(f"   W9 alone complete in {cell['alone']} of {cell['n']}; with {arm}'s block {cell['joined']}; "
                         f"the spot held alone {cell['spot_alone']}, joined {cell['spot_joined']}")
    if report["incomplete_arms"]:
        lines.append("NOT COMPLETE, arms with fewer than ten codes: " + ", ".join(report["incomplete_arms"]))
    return "\n".join(lines)


def write_join(arm, seed):
    """A W9 bundle with the same seed's region block appended to each view's code. Returns the path, or None."""
    whole = S / "bundles" / f"{run_name('w9', seed)}.npz"
    block = S / "bundles" / f"{run_name(arm, seed)}.npz"
    if not (whole.exists() and block.exists()):
        return None
    a, b = np.load(whole, allow_pickle=True), np.load(block, allow_pickle=True)
    if not np.array_equal(a["z_own"], b["z_own"]):
        raise SystemExit(f"{arm} s{seed}: the two bundles' test subjects differ")
    out = S / "joined" / f"w9_{arm}_s{seed}.npz"
    out.parent.mkdir(exist_ok=True)
    arrays = {k: a[k] for k in a.files}
    for key in ("emb_view1", "emb_view2"):
        arrays[key] = np.hstack([a[key], b[key]])
    np.savez_compressed(out, **arrays)
    return out


def gate_c(names_done):
    """The trainer copy's checksum, and each run's recorded arguments against stage 277's E10 run."""
    got = hashlib.sha256((D / "causal" / "stage267" / "warm.py").read_bytes()).hexdigest()[:12]
    reference = json.loads((D / "runs" / REFERENCE / "report.json").read_text())["args"]
    bad = []
    for arm, name in names_done:
        args = json.loads((D / "runs" / name / "report.json").read_text())["args"]
        differ = {k for k in set(args) | set(reference) if args.get(k) != reference.get(k)}
        want = {"content_units": str(ARMS[arm][1]), "code_neighbours": str(ARMS[arm][2]),
                "bank": f"{D.relative_to(ROOT)}/{ARMS[arm][3]}"}
        if differ - MAY_DIFFER or any(args.get(k) != v for k, v in want.items()):
            bad.append(name)
    return {"passes": got == WARM_SHA and not bad,
            "note": f"warm.py {got}; {len(names_done) - len(bad)} of {len(names_done)} runs' arguments are stage 277's "
                    "E10 command but for the bank, width, seed, neighbours and kept checkpoints"
                    + ("" if not bad else "; differ: " + ", ".join(bad))}


def read(workers):
    import tally as T

    jobs, loss_pairs, done, unfinished = [], {}, [], []
    for arm in ARMS:
        for seed in SEEDS:
            name = run_name(arm, seed)
            text = log_text(name)
            bundle = S / "bundles" / f"{name}.npz"
            if not (finished(text) and bundle.exists()):
                if text:
                    unfinished.append(name)
                continue
            done.append((arm, name))
            loss_pairs.setdefault(arm, []).append(losses(text))
            jobs.append((f"{arm}_s{seed}", arm, str(bundle.relative_to(ROOT))))
            floor = S / "bundles" / f"{name}.floor.npz"
            if floor.exists():
                jobs.append((f"f{arm}_s{seed}", "f" + arm, str(floor.relative_to(ROOT))))
    if not jobs:
        raise SystemExit("no finished run with a bundle yet")
    e10 = json.loads((D / "causal" / "stage277" / "a10.json").read_text())
    jobs += [(f"g_{label}", "g", row["path"]) for label, row in e10.items() if label.startswith("e10_")]
    joins = {}
    for arm in REGION:
        for seed in SEEDS:
            path = write_join(arm, seed)
            if path is not None:
                jobs.append((f"j{arm}_s{seed}", "j" + arm, str(path.relative_to(ROOT))))
                joins.setdefault(arm, []).append(seed)
    with ProcessPoolExecutor(workers) as pool:
        rows = dict(pool.map(T.one, jobs))
    names = rows[jobs[0][0]]["names"]
    if names[3] != "spot" or len(names) != 8:
        raise SystemExit(f"the bundles' factors are {names}: not this stage's eight")
    reference = [row for label, row in rows.items() if label.startswith("g_")]
    gates = {
        "C": gate_c(done),
        "T": {"passes": not unfinished, "note": f"{len(done)} runs end in DONE after step {STEPS}"
              + ("" if not unfinished else "; not finished: " + ", ".join(unfinished))},
        "G": {"passes": len(reference) == 10 and all(row["complete"] for row in reference),
              "note": f"stage 277's E10 codes read complete in {sum(row['complete'] for row in reference)} of {len(reference)}"},
    }
    spot = json.loads((S / "gate_s.json").read_text())
    read_s = spot["regions"]["whole"]["lower_view"][spot["names"].index("spot")]
    gates["S"] = {"passes": read_s >= GATE_S, "note": f"the supervised reader finds the spot in the masked bank at {read_s:.2f}"}
    check = subprocess.run([sys.executable, str(S / "mask296.py"), "check", "g09"], cwd=ROOT, capture_output=True, text=True)
    gates["M"] = {"passes": check.returncode == 0, "note": check.stdout.strip().splitlines()[-1] if check.stdout.strip() else "no output"}
    own = {label: row for label, row in rows.items() if label.split("_s")[0].lstrip("f") in ARMS}
    report = verdicts(own, names, loss_pairs)
    report["join"] = {}
    for arm, seeds in joins.items():
        alone = [rows[f"w9_s{s}"] for s in seeds]
        joined = [rows[f"j{arm}_s{s}"] for s in seeds]
        report["join"][arm] = {"n": len(seeds), "alone": int(sum(r["complete"] for r in alone)),
                               "joined": int(sum(r["complete"] for r in joined)),
                               "spot_alone": held_count(alone, names, "spot"), "spot_joined": held_count(joined, names, "spot")}
    if not all(cell["passes"] for cell in gates.values()):
        report["R3"] = "not read: a gate fails"
    (S / "run").mkdir(exist_ok=True)
    (S / "run" / "scores.json").write_text(json.dumps({"rows": rows, "report": report, "gates": gates}, indent=1) + "\n")
    text = show(report, names, gates)
    (S / "run" / "read.txt").write_text(text + "\n")
    print(text)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=("read",))
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    read(a.workers)


if __name__ == "__main__":
    main()

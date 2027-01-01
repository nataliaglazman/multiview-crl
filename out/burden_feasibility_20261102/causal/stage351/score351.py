"""Stage 351's scoring: stage 296's score296.py for two arms, H9 and H11 (rules in causal/stage351/NOTES.md).

    python causal/stage351/score351.py read [--workers 6]     the H9 and H11 codes -> run/scores.json, run/read.txt
    python causal/stage351/score351.py check [--workers 6]    stage 296's saved W9 and W11 codes on bank L, read again: they
                                                              must equal its saved scores -> gates/scorer_check.txt

Functions kept from score296.py are unchanged; the region arms, gates S and M, R2, R3 and the join are gone, and this
stage's reading and Fisher test against bank L's saved W9 codes are new. Run from the repository root.
"""

import argparse
import hashlib
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

S = Path(__file__).resolve().parent
D = S.parents[1]
ROOT = D.parents[1]
sys.path.insert(0, str(D / "causal" / "stage278"))

P = "ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s283h"
ARMS = {  # arm -> (name stem, units, neighbours, bank)
    "h9": (f"{P}_codebatch_predict0_c9_20k", 9, 31, "bank_causal_nofield_fixedpos_s283h_s351"),
    "h11": (f"{P}_codebatch_predict0_c11_20k", 11, 31, "bank_causal_nofield_fixedpos_s283h_s351"),
}
L_SCORES = D / "causal" / "stage296" / "run" / "scores.json"
SEEDS = tuple(range(6, 16))
STEPS = 20000
HOLD, LINE = 0.40, 0.13
NOT, SOME, LEARNED = "not learned", "learned in some seeds", "learned"
WARM_SHA = "cee2a4d38d02"
REFERENCE = "ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_codebatch_predict0_c10_20k_s66"  # an E10 run of stage 277
MAY_DIFFER = {"bank", "content_units", "seed", "code_neighbours", "keep_checkpoints", "out"}
READING = {
    LEARNED: "dimming alone is enough to cause the loss in the second network at matched width",
    SOME: "partly; no firm claim",
    NOT: "the second network misses the spot even at full strength, so its loss on L cannot be blamed on dimming",
}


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


def fisher(h_held, l_held, n=len(SEEDS)):
    from scipy.stats import fisher_exact

    return float(fisher_exact([[h_held, n - h_held], [l_held, n - l_held]], alternative="greater")[1])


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


def verdict(rows, twins, names, l_held, main=True):
    """The word, the reading (H9 only) and Fisher's test, only when all ten codes are there."""
    held = held_count(rows, names, "spot")
    out = {"held": held, "codes": len(rows), "complete": int(sum(row["complete"] for row in rows)),
           "parts": describe(rows, names), "untrained": describe(twins, names) if twins else None}
    if len(rows) == len(SEEDS):
        out.update(word=word(held), reading=READING[word(held)] if main else "described: completes the figure, supports no claim about dimming", fisher_p=fisher(held, l_held), l_held=l_held)
    else:
        out.update(word=None, reading="no word: fewer than ten codes")
    return out


def show(reports, seeds, names, gates):
    lines = ["Stage 351, bank H, second network (kernel readout, 1,000 test subjects; held = .40 or more in both views)", ""]
    lines += [f"gate {g}: {'passes' if c['passes'] else 'FAILS'} ({c['note']})" for g, c in gates.items()]
    for arm, report in reports.items():
        lines += ["", f"== {arm.upper()}, {ARMS[arm][1]} units: the spot is held in {report['held']} of {report['codes']} codes: {report['word']}",
                  f"   reading: {report['reading']}"]
        if report.get("fisher_p") is not None:
            lines.append(f"   against bank L ({report['l_held']} of 10): Fisher, one side, p = {report['fisher_p']:.4f}")
        lines.append(f"   complete by stage 96's rule: {report['complete']}")
        lines.append("   codes holding " + " ".join(f"{n} {report['parts'][n]['held']}" for n in names))
        lines.append("   median read   " + " ".join(f"{n} {report['parts'][n]['median']:.2f}" for n in names))
        if report["untrained"]:
            lines.append("   untrained     " + " ".join(f"{n} {report['untrained'][n]['median']:.2f}" for n in names))
        lines += [f"   s{s}: spot T1 {c['T1']:.2f} FLAIR {c['FLAIR']:.2f}; loss at step 50 {c['loss'][0]}, at the end {c['loss'][1]}"
                  for s, c in seeds[arm].items()]
    return "\n".join(lines)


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


def saved_l(groups):
    """Stage 296's saved rows on bank L, for its arms in ``groups``."""
    rows = json.loads(L_SCORES.read_text())["rows"]
    return {label: row for label, row in rows.items() if row["group"] in groups}


def check(workers):
    import tally as T

    old = saved_l(("w9", "w11"))
    with ProcessPoolExecutor(workers) as pool:
        new = dict(pool.map(T.one, [(label, row["group"], row["path"]) for label, row in old.items()]))
    gap = max(float(np.abs(np.subtract(new[k][v]["r2"], old[k][v]["r2"])).max()) for k in old for v in ("T1", "FLAIR"))
    names = new["w9_s6"]["names"]
    same = all(new[k]["complete"] == old[k]["complete"] for k in old) and [
        held_count([r for r in new.values() if r["group"] == g], names, "spot") for g in ("w9", "w11")] == [2, 7]
    text = "\n".join([f"{k}: spot {new[k]['T1']['r2'][3]:.4f} / {new[k]['FLAIR']['r2'][3]:.4f}, saved "
                      f"{old[k]['T1']['r2'][3]:.4f} / {old[k]['FLAIR']['r2'][3]:.4f}" for k in old]
                     + [f"largest difference over all eight parts, both views, all codes: {gap:.1e}",
                        "SCORER REPRODUCES" if len(old) == 20 and same and gap < 1e-6 else "SCORER DOES NOT REPRODUCE"])
    (S / "gates" / "scorer_check.txt").write_text(text + "\n")
    print(text)


def read(workers):
    import tally as T

    jobs, seeds, done, unfinished = [], {arm: {} for arm in ARMS}, [], []
    for arm in ARMS:
        for seed in SEEDS:
            name = run_name(arm, seed)
            text = log_text(name)
            bundle = S / "bundles" / f"{name}.npz"
            if not (finished(text) and bundle.exists()):
                unfinished.append(name)
                continue
            done.append((arm, name))
            seeds[arm][seed] = {"loss": losses(text)}
            jobs.append((f"{arm}_s{seed}", arm, str(bundle.relative_to(ROOT))))
            floor = S / "bundles" / f"{name}.floor.npz"
            if floor.exists():
                jobs.append((f"f{arm}_s{seed}", "f" + arm, str(floor.relative_to(ROOT))))
    if not jobs:
        raise SystemExit("no finished run with a bundle yet")
    e10 = json.loads((D / "causal" / "stage277" / "a10.json").read_text())
    jobs += [(f"g_{label}", "g", row["path"]) for label, row in e10.items() if label.startswith("e10_")]
    with ProcessPoolExecutor(workers) as pool:
        rows = dict(pool.map(T.one, jobs))
    names = rows[jobs[0][0]]["names"]
    if names[3] != "spot" or len(names) != 8:
        raise SystemExit(f"the bundles' factors are {names}: not this stage's eight")
    reference = [row for label, row in rows.items() if label.startswith("g_")]
    bank = (S / "gates" / "bank_gate_amended.txt").read_text().strip().splitlines()[-1]
    gates = {
        "bank": {"passes": bank == "BANK MATCHES", "note": bank},
        "C": gate_c(done),
        "T": {"passes": not unfinished, "note": f"{len(done)} runs end in DONE after step {STEPS}"
              + ("" if not unfinished else "; not finished: " + ", ".join(unfinished))},
        "G": {"passes": len(reference) == 10 and all(row["complete"] for row in reference),
              "note": f"stage 277's E10 codes read complete in {sum(row['complete'] for row in reference)} of {len(reference)}"},
    }
    reports = {}
    for arm in ARMS:
        if not seeds[arm]:
            continue
        for seed, cell in seeds[arm].items():
            cell.update({v: rows[f"{arm}_s{seed}"][v]["r2"][3] for v in ("T1", "FLAIR")})
        l_held = held_count(saved_l(("w" + arm[1:],)).values(), names, "spot")
        reports[arm] = verdict([rows[f"{arm}_s{s}"] for s in seeds[arm]], [r for k, r in rows.items() if k.startswith(f"f{arm}_")],
                               names, l_held, main=arm == "h9")
        others = all(cell["passes"] for gate, cell in gates.items() if gate != "T")
        if not others or len(seeds[arm]) < len(SEEDS):  # gate T counts per arm: ten finished runs
            reports[arm]["reading"] = "not read: a gate fails"
    (S / "run").mkdir(exist_ok=True)
    (S / "run" / "scores.json").write_text(json.dumps({"rows": rows, "reports": reports, "seeds": seeds, "gates": gates}, indent=1) + "\n")
    text = show(reports, seeds, names, gates)
    (S / "run" / "read.txt").write_text(text + "\n")
    print(text)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=("read", "check"))
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    {"read": read, "check": check}[a.step](a.workers)


if __name__ == "__main__":
    main()

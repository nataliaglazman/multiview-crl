"""Stage 295's scoring on the PC (rules in causal/stage295/NOTES.md, written 21 Dec 14:44 before any bank was built).

    python causal/stage295/score295.py bundle              a bundle per finished run, on its bank's 1,000 test subjects
    python causal/stage295/score295.py read [--workers 6]  stage 96's kernel readout through stage 278's tally.py for
                                                           every bundle and for stage 279's anchors (run/scores.json),
                                                           then the gates and rules R1-R4 (run/read.txt)

Run from the repository root. Only banks that passed their gates (gates.json) are read. A cell (one dose at one
width) is read only when all ten of its runs are finished and bundled; a missing run is named.
"""

import argparse
import json
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

S = Path(__file__).resolve().parent
D = S.parents[1]
ROOT = D.parents[1]
sys.path.insert(0, str(D / "causal" / "stage278"))

DOSE = {"a10": 0.1, "a20": 0.2, "a40": 0.4, "a63": 0.6324555320336759}
EXTRA = "a63"  # the one more dose the rules place after the first reading (22 Dec 14:24): sqrt(0.4 * 1)
LOW, MAIN = 0.05, 1.0  # stage 279's bank S1 and the main bank: the two ends, known before the rules
WIDTHS = (8, 10)
SEEDS = tuple(range(6, 16))
HOLD, BARS = 0.40, (0.30, 0.40, 0.50)
NOT, SOME, LEARNED = "not learned", "learned in some seeds", "learned"
RANK = {NOT: 0, SOME: 1, LEARNED: 2}
MOVED, SHARED, STAYED, MIXED = "the loss moved to sulcal", "the loss is shared", "the loss stayed with burden", "mixed"
UNREAD = "cannot be read (fewer than two incomplete 8-unit codes)"
ROOM = "the 8-unit code is complete less often; spare units restore it"
NO_ROOM, UNDECIDED = "no width effect shown", "not decided"
GENERAL = ("the matched-width loss is not burden's alone: with room for one part too few, the code drops the weaker "
           "part")
BURDEN = "the loss stays with burden, however weak sulcal is"
ABSENT = "the main bank's failure did not appear at these doses"
ORDER = "not in order: reported cell by cell, no general reading"
ANCHORS = {  # the table "Known before these rules": (sulcal held, burden held, complete) of ten codes
    "s1_c8": (0, 10, 0), "s1_c10": (0, 10, 0), "m_c8": (10, 7, 6),
}
MAIN_10_WORD = LEARNED  # the main bank at 10 units: 15 of 15 hold sulcal and are complete (other seeds)


def run_name(letter, units, seed):
    return (f"ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_s295{letter}_abl_codebatch_predict1"
            f"_c{units}_20k_a100_s{seed}")


def log_text(name):
    path = D / "logs" / f"{name}.log"
    return path.read_bytes().replace(b"\0", b"").decode(errors="replace") if path.exists() else ""


def finished(text):
    lines = text.strip().splitlines()
    return bool(lines) and lines[-1].strip() == "DONE" and any(l.startswith("step 20000 ") for l in lines)


def bundle():
    made = 0
    for letter in DOSE:
        for units in WIDTHS:
            for seed in SEEDS:
                name = run_name(letter, units, seed)
                out = D / "causal" / f"{name}.npz"
                if not finished(log_text(name)) or out.exists():
                    continue
                log = S / "logs" / f"bundle_{letter}_c{units}_s{seed}.log"
                log.parent.mkdir(exist_ok=True)
                with open(log, "w") as handle:
                    subprocess.run([sys.executable, str(D / "causal_bundle.py"), str(D / "runs" / name), str(out)],
                                   cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT, check=True)
                made += 1
                print(f"bundle {letter} c{units} s{seed}", flush=True)
    print(f"{made} bundles made")


def word(held):
    return NOT if held <= 2 else (LEARNED if held >= 8 else SOME)


def lower(row, i):
    return min(row["T1"]["r2"][i], row["FLAIR"]["r2"][i])


def held_count(rows, names, part, bar=HOLD):
    i = names.index(part)
    return int(sum(lower(row, i) >= bar for row in rows))


def mean_shares(row):
    return np.mean([row[v]["lost_shares"] for v in ("T1", "FLAIR")], axis=0)


def cell(rows, names):
    """One cell's counts and described numbers."""
    sulcal, burden = names.index("sulcal"), names.index("burden")
    out = {"n": len(rows), "sulcal_held": held_count(rows, names, "sulcal"), "burden_held": held_count(rows, names, "burden"),
           "complete": int(sum(row["complete"] for row in rows)),
           "median": {n: float(np.median([lower(row, i) for row in rows])) for i, n in enumerate(names)},
           "sulcal_at_bars": {str(bar): held_count(rows, names, "sulcal", bar) for bar in BARS},
           "sulcal_reads": sorted(float(lower(row, sulcal)) for row in rows)}
    out["word"] = word(out["sulcal_held"])
    incomplete = [row for row in rows if not row["complete"]]
    out["incomplete"] = len(incomplete)
    if incomplete:
        shares = np.mean([mean_shares(row) for row in incomplete], axis=0)
        out["s"], out["b"] = float(shares[sulcal]), float(shares[burden])
    holds = [lower(row, sulcal) >= HOLD for row in rows]
    for key, flag in (("burden_where_sulcal_held", True), ("burden_where_sulcal_not_held", False)):
        reads = [lower(row, burden) for row, h in zip(rows, holds) if h == flag]
        out[key] = float(np.mean(reads)) if reads else None
    return out


def in_order(words_at_10):
    """R1's order: dose -> word at 10 units, the two ends included. True when the words never step down."""
    ranks = [RANK[words_at_10[d]] for d in sorted(words_at_10)]
    return all(a <= b for a, b in zip(ranks, ranks[1:]))


def qualifies(cell10):
    return cell10["word"] == LEARNED and cell10["complete"] >= 8


def r2(pairs):
    """pairs: for each qualifying new dose, (complete at 8 units, n, complete at 10 units, n)."""
    from scipy.stats import fisher_exact

    if not pairs:
        return {"word": "not read: no new dose qualifies"}
    c8, n8, c10, n10 = (sum(p[i] for p in pairs) for i in range(4))
    p = float(fisher_exact([[c8, n8 - c8], [c10, n10 - c10]], alternative="less")[1])
    if p < 0.05:
        text = ROOM
    else:
        text = NO_ROOM if len(pairs) >= 2 else UNDECIDED
    return {"word": text, "p": p, "pooled": [c8, n8, c10, n10], "doses": len(pairs)}


def r3(cell8):
    if cell8["incomplete"] < 2:
        return UNREAD
    s, b = cell8["s"], cell8["b"]
    if s >= 0.50:
        return MOVED
    if s >= 0.25:
        return SHARED
    return STAYED if b >= 0.50 else MIXED


def extra_dose(doses, qualifying, r3_words):
    """The one more dose the rule places, or None. doses: the new doses read, ascending."""
    if not qualifying:
        return float(np.sqrt(max(doses) * MAIN))
    lowest = min(qualifying)
    below = [d for d in [LOW, *doses] if d < lowest]
    if r3_words[lowest] in (STAYED, UNREAD) and max(below) not in qualifying:
        return float(np.sqrt(max(below) * lowest))
    return None


def r4(ordered, qualifying, room, r3_words, extra_pending):
    if not ordered:
        return ORDER
    if not qualifying:
        return UNDECIDED + " (no new dose qualifies)"
    if room["word"] == NO_ROOM:
        return ABSENT
    if room["word"] != ROOM:
        return UNDECIDED + " (R2)"
    which = r3_words[min(qualifying)]
    if which == MOVED:
        return GENERAL
    if which == SHARED:
        return GENERAL + " (the weaker form: the loss is shared)"
    if which == STAYED:
        return BURDEN if not extra_pending else UNDECIDED + " (the extra dose comes first)"
    return UNDECIDED + f" (R3: {which})"


def verdicts(cells, extra_done=False):
    """cells: (dose, units) -> cell(), for the new doses whose two cells are complete and for stage 279's S1."""
    doses = sorted({d for d, _ in cells if d not in (LOW, MAIN)})
    words10 = {d: cells[(d, 10)]["word"] for d in [LOW, *doses] if (d, 10) in cells}
    words10[MAIN] = MAIN_10_WORD
    ordered = in_order(words10)
    qualifying = [d for d in doses if qualifies(cells[(d, 10)])]
    pairs = [(cells[(d, 8)]["complete"], cells[(d, 8)]["n"], cells[(d, 10)]["complete"], cells[(d, 10)]["n"])
             for d in qualifying]
    room = r2(pairs)
    r3_words = {d: r3(cells[(d, 8)]) for d in qualifying}
    extra = None if extra_done or not doses else extra_dose(doses, qualifying, r3_words)
    return {"doses": doses, "words_at_10": {str(d): w for d, w in sorted(words10.items())}, "in_order": ordered,
            "qualifying": qualifying, "R2": room, "R3": {str(d): w for d, w in r3_words.items()},
            "extra_dose": extra, "R4": r4(ordered, qualifying, room, r3_words, extra is not None)}


def show(cells, report, gates, b3, missing):
    lines = ["Stage 295 (kernel readout, 1,000 test subjects; a read is the lower of the two views; held = .40 or more)", ""]
    for gate, g in gates.items():
        lines.append(f"gate {gate}: {'passes' if g['passes'] else 'FAILS'} ({g['note']})")
    lines += ["", "dose   units  sulcal held  burden held  complete  word                    s     b     sulcal's median read"]
    for (dose, units), c in sorted(cells.items()):
        share = f"{c['s']:.2f}  {c['b']:.2f}" if "s" in c else "  -     - "
        lines.append(f"x {dose:<5g} {units:>4}   {c['sulcal_held']:>2} of {c['n']:<2}     {c['burden_held']:>2} of {c['n']:<2}     "
                     f"{c['complete']:>2} of {c['n']:<2}  {c['word']:22s}  {share}  {c['median']['sulcal']:.2f}")
    lines += ["", "Described:"]
    for (dose, units), c in sorted(cells.items()):
        bars = ", ".join(f"at {bar} {n}" for bar, n in c["sulcal_at_bars"].items())
        held, lost = c["burden_where_sulcal_held"], c["burden_where_sulcal_not_held"]
        burden = " | burden's read where sulcal is held " + ("-" if held is None else f"{held:.2f}") + \
                 ", where it is not " + ("-" if lost is None else f"{lost:.2f}")
        lines.append(f"   x {dose:g}, {units} units: sulcal held {bars}; reads {' '.join(f'{v:.2f}' for v in c['sulcal_reads'])}{burden}")
    if b3:
        lines.append("   the supervised reader's sulcal read from the scans (gate B3): "
                     + ", ".join(f"x {d:g} {v:.2f}" for d, v in sorted(b3.items())))
    lines += ["", "R1, the words at 10 units by dose: " + ", ".join(f"x {d} {w}" for d, w in report["words_at_10"].items())
              + (" (in order)" if report["in_order"] else " (NOT IN ORDER)")]
    lines.append("doses that qualify (10-unit cell learned, 8 or more complete): "
                 + (", ".join(f"x {d:g}" for d in report["qualifying"]) or "none"))
    room = report["R2"]
    lines.append(f"R2: {room['word']}" + (f" (pooled {room['pooled'][0]} of {room['pooled'][1]} complete at 8 units against "
                                          f"{room['pooled'][2]} of {room['pooled'][3]} at 10; p = {room['p']:.4f}; "
                                          f"{room['doses']} dose(s))" if "pooled" in room else ""))
    for dose, text in report["R3"].items():
        lines.append(f"R3, x {dose}: {text}")
    if report["extra_dose"] is not None:
        lines.append(f"The rule places one more dose: x {report['extra_dose']:.3g} (not built; needs the user's OK)")
    lines.append(f"R4: {report['R4']}")
    if missing:
        lines.append("NOT COMPLETE, runs not finished or without a bundle (gate G1): " + ", ".join(missing))
    return "\n".join(lines)


def gate_g1():
    """Every job start named an A100 (the jobs' own logs, copied back by wait295.sh)."""
    starts = [line for path in sorted((S / "logs").glob("stage295_*.log"))
              for line in path.read_bytes().replace(b"\0", b"").decode(errors="replace").splitlines() if " START " in line]
    other = [line for line in starts if "A100" not in line]
    return {"passes": bool(starts) and not other, "note": f"{len(starts)} job starts, {len(other)} not on an A100"}


def gate_g3():
    """The fourth amendment: runs finished under stage 301's copy against their earlier logs by the cluster's trainer
    (copy295.py writes run/copy_check.json from Run:ai's logs)."""
    made = [run_name(letter, units, seed) for letter in DOSE for units in WIDTHS for seed in SEEDS
            if "stage301/warm.py" in log_text(run_name(letter, units, seed)).split("\n", 1)[0]]
    path = S / "run" / "copy_check.json"
    if not path.exists():
        return {"passes": not made, "note": "no run on the PC was finished under stage 301's copy" if not made
                else f"{len(made)} runs were finished under stage 301's copy and copy295.py has not run"}
    check = json.loads(path.read_text())
    unseen = [name for name in made if name not in check["copy_runs"]]
    note = check["note"] + (f"; {len(unseen)} copy-trained runs on the PC are not in the check" if unseen else "")
    return {"passes": bool(check["passes"]) and not unseen, "note": note}


def first_reading_differs(rows, folder=None):
    """The codes read before the extra dose (run/first/scores.json) must read the same in this call: their names if not."""
    path = (folder or S / "run" / "first") / "scores.json"
    if not path.exists():
        return ["run/first/scores.json is missing"]
    first = json.loads(path.read_text())["rows"]
    same = lambda a, b: (a["complete"] == b["complete"]  # noqa: E731
                         and all(np.allclose(a[v]["r2"], b[v]["r2"], atol=1e-4, rtol=0) for v in ("T1", "FLAIR")))
    return [label for label, row in first.items() if label not in rows or not same(row, rows[label])]


def read(workers):
    import tally as T

    gates_json = json.loads((S / "gates.json").read_text())
    letters = [k for k in DOSE if gates_json.get(k, {}).get("passes")]
    jobs, missing, complete_cells = [], [], []
    for letter in letters:
        for units in WIDTHS:
            found = []
            for seed in SEEDS:
                name = run_name(letter, units, seed)
                path = D / "causal" / f"{name}.npz"
                if finished(log_text(name)) and path.exists():
                    found.append((f"{letter}_c{units}_s{seed}", f"{letter}_c{units}", str(path.relative_to(ROOT))))
                else:
                    missing.append(f"{letter}_c{units}_s{seed}")
            if len(found) == len(SEEDS):
                jobs += found
                complete_cells.append((letter, units))
    anchors = json.loads((D / "causal" / "stage279" / "scores.json").read_text())["rows"]
    jobs += [(label, label.rsplit("_s", 1)[0], row["path"]) for label, row in anchors.items()
             if label.rsplit("_s", 1)[0] in ANCHORS]
    with ProcessPoolExecutor(workers) as pool:
        rows = dict(pool.map(T.one, jobs))
    changed = first_reading_differs(rows)
    names = next(iter(rows.values()))["names"]
    if len(names) != 7 or "sulcal" not in names:
        raise SystemExit(f"the bundles' factors are {names}: not the main bank's seven")
    groups = {}
    for label, row in rows.items():
        groups.setdefault(label.rsplit("_s", 1)[0], []).append(row)
    anchor_cells = {arm: cell(groups[arm], names) for arm in ANCHORS}
    wrong = [arm for arm, want in ANCHORS.items()
             if (anchor_cells[arm]["sulcal_held"], anchor_cells[arm]["burden_held"], anchor_cells[arm]["complete"]) != want]
    gates = {"G1": gate_g1(),
             "G2": {"passes": not wrong, "note": "S1's twenty codes and the main bank's ten 8-unit codes give the rules' table"
                    + ("" if not wrong else "; differ: " + ", ".join(wrong))},
             "G3": gate_g3()}
    if EXTRA in letters:
        gates["the first reading"] = {"passes": not changed, "note": "the 90 codes of the first reading read the same again"
                                      if not changed else "read differently now: " + ", ".join(changed[:6])}
    cells = {(LOW, 8): anchor_cells["s1_c8"], (LOW, 10): anchor_cells["s1_c10"], (MAIN, 8): anchor_cells["m_c8"]}
    for letter in letters:
        if (letter, 8) in complete_cells and (letter, 10) in complete_cells:
            for units in WIDTHS:
                cells[(DOSE[letter], units)] = cell(groups[f"{letter}_c{units}"], names)
    report = verdicts(cells, extra_done=EXTRA in letters)
    if missing:
        report["R4"] = "not read: runs are missing (gate G1)"
    if not all(g["passes"] for g in gates.values()):
        report["R4"] = "not read: a gate fails"
    b3 = {DOSE[k]: gates_json[k]["read_lower_view"] for k in letters}
    (S / "run").mkdir(exist_ok=True)
    stored = {"rows": rows, "cells": {f"{d:g}_c{u}": c for (d, u), c in cells.items()}, "report": report, "gates": gates}
    (S / "run" / "scores.json").write_text(json.dumps(stored, indent=1) + "\n")
    text = show(cells, report, gates, b3, missing)
    (S / "run" / "read.txt").write_text(text + "\n")
    print(text)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=("bundle", "read"))
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    bundle() if a.step == "bundle" else read(a.workers)


if __name__ == "__main__":
    main()

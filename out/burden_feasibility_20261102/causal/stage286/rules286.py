"""Stage 286's verdicts (rules: causal/stage286/NOTES.md, written 21 Dec 08:32 before any result): the regional codes
against the best whole-brain code (G10) and whole brain at the regional width (G128), read by stage 96's kernel readout.
    python rules286.py READS_JSON [--logs DIR] [--summary TXT]
Labels in READS_JSON: r275_s*, r285_s* (regional), g10_s*, g128_s* (whole brain), fr275_s*, fg128_s* (untrained).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]
sys.path.insert(0, str(D / "causal" / "stage277"))
import summary277 as S77  # noqa: E402

NAMES = ("brain", "ventricle", "burden", "thickness", "temporal", "lr", "sulcal")
VIEWS = ("T1", "FLAIR")
MARGIN, TOL = 0.05, 0.01
G128_PREFIX = "ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_codebatch_predict0_c128_20k_s"
SEEDS = {"r275": (166, 167, 168, 169, 170), "r285": (166, 167, 168, 169, 170), "g10": tuple(range(66, 76)),
         "g128": (166, 167, 168, 169, 170)}


def group(reads, prefix):
    return {int(k.rsplit("_s", 1)[1]): v for k, v in reads.items() if k.rsplit("_s", 1)[0] == prefix}


def weaker(row, f):
    return min(row[v]["own_r2"][f] for v in VIEWS)


def rule_q(rows):
    n, k = len(rows), sum(r["complete_kernel"] for r in rows.values())
    hi, lo = (9, 2) if n == 10 else (4, 1)
    return k, n, "complete" if k >= hi else "not complete" if k <= lo else "mixed"


def rule_f(a_rows, b_rows):
    """Per own part: (Δ = median a − median b, word), a the regional arm, b the whole-brain arm."""
    out = {}
    for f in NAMES:
        a = np.array([weaker(r, f) for r in a_rows.values()])
        b = np.array([weaker(r, f) for r in b_rows.values()])
        delta = float(np.median(a) - np.median(b))
        if delta >= MARGIN and a.min() > b.max():
            word = "the regional code reads more"
        elif delta <= -MARGIN and b.min() > a.max():
            word = "the whole-brain code reads more"
        elif abs(delta) < MARGIN:
            word = "level"
        else:
            word = "unresolved"
        out[f] = (delta, word)
    return out


def answer(f10, f128):
    more = [f for f, (_, w) in f10.items() if w == "the regional code reads more"]
    less = [f for f, (_, w) in f10.items() if w == "the whole-brain code reads more"]
    if more and not less:
        beyond = [f for f in more if f128 is not None and f128[f][1] == "the regional code reads more"]
        if f128 is None:
            return f"the regional code holds more than the best whole-brain code ({', '.join(more)}); width not read"
        tail = (f", and not only through its width ({', '.join(beyond)})" if beyond else ", only through its width")
        return f"the regional code holds more than the best whole-brain code ({', '.join(more)}){tail}"
    if less and not more:
        return f"it holds less ({', '.join(less)})"
    if more and less:
        return f"each holds what the other misses (regional: {', '.join(more)}; whole brain: {', '.join(less)})"
    if all(w == "level" for _, w in f10.values()):
        return "level"
    return "as they stand: " + "; ".join(f"{f} {w}" for f, (_, w) in f10.items())


def gate_g(g10, a10):
    problems = []
    for s, row in g10.items():
        old = a10.get(f"e10_s{s}")
        if old is None:
            problems.append(f"g10_s{s} has no stage 277 row")
            continue
        gap = max(abs(row[v]["kernel"][i] - old[v]["kernel"][i]) for v in VIEWS for i in (0, 1))
        if gap > TOL or row["complete_kernel"] != old["holds_kernel"]:
            problems.append(f"g10_s{s}: gap {gap:.4f}, verdict {row['complete_kernel']} / {old['holds_kernel']}")
    if len(g10) != 10:
        problems.append(f"{len(g10)} of 10 E10 codes read")
    return problems


def gate_tl(logs):
    out = {}
    for s in SEEDS["g128"]:
        p = Path(logs) / f"{G128_PREFIX}{s}.log"
        out[s] = S77.log_gates(p.read_text(errors="replace")) if p.exists() else (False, False, None, None)
    return out


def rules(reads_json, logs=None, summary=None):
    reads = json.loads(Path(reads_json).read_text())
    lines, report = [], {}
    say = lines.append
    say("stage 286: the regional codes against the best whole-brain code (rules: NOTES.md, 21 Dec 08:32)")
    g10, g128 = group(reads, "g10"), group(reads, "g128")
    problems = gate_g(g10, json.loads((D / "causal" / "stage277" / "a10.json").read_text()))
    report["gate_G"] = problems or "passes"
    say(f"gate G (E10 re-read as stage 277's): {'passes' if not problems else 'FAILS: ' + '; '.join(problems)}")
    if problems:
        print("\n".join(lines))
        return report
    g128_ok = False
    if logs:
        tl = gate_tl(logs)
        report["gate_TL"] = {s: list(v) for s, v in tl.items()}
        g128_ok = all(t for t, _, _, _ in tl.values()) and len(g128) == 5
        say(f"gate T (G128 trained, 5 bundled): {'passes' if g128_ok else 'FAILS'}; gate L: "
            + ", ".join(f"s{s} {'learned' if l else 'NOT LEARNED'} ({a} -> {b})" for s, (_, l, a, b) in tl.items()))
        g128 = {s: r for s, r in g128.items() if tl[s][1]}  # a run failing L counts as not complete: dropped, named
    arms = [("g10", g10)] + ([("g128", g128)] if g128_ok else [])
    for prefix in ("r275", "r285"):
        rows = group(reads, prefix)
        if len(rows) == 5:
            arms.append((prefix, rows))
    for prefix, rows in arms:
        k, n, word = rule_q(rows)
        report[f"Q_{prefix}"] = [k, n, word]
        say(f"rule Q {prefix}: complete in {k} of {n}: {word}")
        for s, r in sorted(rows.items()):
            say(f"   {prefix}_s{s} ({r['units']} units): kernel last {r['T1']['kernel'][0]:.2f}/{r['FLAIR']['kernel'][0]:.2f}, "
                f"pair {r['T1']['kernel'][1]:.2f}/{r['FLAIR']['kernel'][1]:.2f}; own parts, weaker view: "
                + " ".join(f"{f} {weaker(r, f):.2f}" for f in NAMES))
    for prefix, rows in arms:
        if not prefix.startswith("r"):
            continue
        f10 = rule_f(rows, g10)
        f128 = rule_f(rows, g128) if g128_ok else None
        report[f"F10_{prefix}"] = f10
        report[f"F128_{prefix}"] = f128
        for name, table in (("F10", f10), ("F128", f128)):
            if table is not None:
                say(f"rule {name} {prefix}: " + "; ".join(f"{f} {d:+.3f} {w}" for f, (d, w) in table.items()))
        report[f"answer_{prefix}"] = answer(f10, f128)
        say(f"ANSWER {prefix}: {report[f'answer_{prefix}']}")
    if g128_ok:
        say("   described G128 - G10 (medians, weaker view): "
            + " ".join(f"{f} {np.median([weaker(r, f) for r in g128.values()]) - np.median([weaker(r, f) for r in g10.values()]):+.3f}"
                       for f in NAMES))
    for prefix in ("fr275", "fg128"):
        rows = group(reads, prefix)
        if rows:
            say(f"   described untrained {prefix[1:]}: complete {sum(r['complete_kernel'] for r in rows.values())} of "
                f"{len(rows)}; own parts, weaker view, median: "
                + " ".join(f"{f} {np.median([weaker(r, f) for r in rows.values()]):.2f}" for f in NAMES))
    for prefix, rows in arms:
        say(f"   described linear {prefix}: complete {sum(r['complete_linear'] for r in rows.values())} of {len(rows)}")
    text = "\n".join(lines) + "\n"
    print(text)
    if summary:
        Path(summary).write_text(text)
        Path(summary).with_suffix(".json").write_text(json.dumps(report, indent=1, default=str))
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("reads")
    p.add_argument("--logs")
    p.add_argument("--summary")
    a = p.parse_args()
    rules(a.reads, a.logs, a.summary)


if __name__ == "__main__":
    main()

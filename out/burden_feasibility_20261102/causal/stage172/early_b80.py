"""Stage 172, an early read of arm B80 alone (10 Dec, the user's OK to export B80's runs as they finish): rule R172 and
B80's L172 need only B80's five runs, so they can be read before D80's runs end. The rules are unchanged (HANDOFF
section 6, written 10 Dec 05:51). This is score.py's own code, unchanged, run with ARMS = ("b80",) and without the
described part, then the lines of score.py's rules() that need B80 alone. The full scoring of all ten runs (wait.sh)
follows unchanged and is the record; where the two differ, the full scoring stands.

    python early_b80.py OUT_JSON EXPORT_DIR [--text TXT] [--jobs 6] [--from-json]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import score as S  # noqa: E402


def lines_b80(report, stage167_score=S.STAGE167 / "score.json"):
    step_a = json.loads(S.S6.STEP_A.read_text())
    ents = report["entries"]
    b = report["arms"]["b80"]
    lines = ["stage 172, early read of B80 alone (score.py's code with ARMS = ('b80',), no described part; the full "
             "scoring of all ten runs follows and is the record)"]
    for s, r in b.items():
        must = " ".join(f"{k}{'' if r['held'][k] else '!'}" for k in ents if k.split("|")[1] in S.S6.MUST)
        lines.append(f"  s{s}: held {r['held_n']}/{len(ents)} at 80,000 (floor {r['floor_held_n']}; at 40,000 "
                     f"{r['held_40000_n']}); must {must}; {'passes' if r['passes'] else 'fails'}; "
                     f"width {S.S7.run_width(r['width']):.2f}")
    counts = [(S.factor_held(r["held"], "sulcal"), S.factor_held(r["held"], "lr")) for r in b.values()]
    lines.append(f"rule R172 (B80 at 80,000; sulcal / lr entries held of 15, by seed {', '.join(b)}): "
                 f"{' '.join(f'{x}/{y}' for x, y in counts)}: {S.verdict_r172(counts)}")
    passed = sum(r["passes"] for r in b.values())
    floor = float(np.median([r["floor_held_n"] / len(ents) for r in b.values()]))
    verdict = S.verdict_runs(passed, len(b))
    if floor >= S.S6.FLOOR_LINE:
        verdict += " (marked: the floors hold at least half the entries, so no evidence of training)"
    lines.append(f"rule L172 (B80 at 80,000): {passed} of {len(b)} runs pass; floors hold a median {floor:.0%}: "
                 f"{verdict}")
    lines.append("-- described")
    per = "; ".join(f"{f} {'/'.join(str(S.factor_held(r['held_40000'], f)) for r in b.values())} -> "
                    f"{'/'.join(str(S.factor_held(r['held'], f)) for r in b.values())}" for f in S.FACTORS)
    lines.append(f"  entries held per factor by seed, 40,000 -> 80,000: {per}")
    sh = "; ".join(f"{f} {np.median([x['shares_40000'][f] for x in b.values()]):.2f} -> "
                   f"{np.median([x['shares'][f] for x in b.values()]):.2f}" for f in S.FACTORS)
    g09 = " ".join(f"{S.share(x['reads']['trained'], step_a, S.G09_BURDEN):.2f}" for x in b.values())
    lines.append(f"  share of u, median over a factor's entries then seeds, 40,000 -> 80,000: {sh}; "
                 f"{S.G09_BURDEN} by seed at 80,000: {g09}")
    if Path(stage167_score).exists():
        ref = json.loads(Path(stage167_score).read_text())["arms"]["b"]
        b40 = " ".join(str(ref[s]["held_n"]) for s in b if s in ref)
        lines.append(f"  held at 40,000 by seed: stage 167's B {b40}; B80 "
                     f"{' '.join(str(x['held_40000_n']) for x in b.values())}")
    recs = [x["record"] for x in b.values() if "record" in x]
    if recs:
        txt = "; ".join(f + " " + " ".join(f"{np.median([rc[f][s] for rc in recs if s in rc[f]]):.2f}"
                                           for s in map(str, S.RECORD_STEPS) if any(s in rc[f] for rc in recs))
                        for f in ("lr", "sulcal", "burden"))
        lines.append(f"  training record (ridge R2, full factor, lower view; steps "
                     f"{', '.join(f'{s // 1000}k' for s in S.RECORD_STEPS)}): {txt}")
    for s, x in b.items():
        if "last" in x:
            lo = x["last"]["loss"]
            others = [v for k, v in lo.items() if k not in ("mean", "g09")]
            lines.append(f"  s{s}: loss {x['curves']['loss_first']:.2f} -> {lo['mean']:.2f}; g09 {lo['g09']:.2f} "
                         f"(others {min(others):.2f}-{max(others):.2f}); g09 cross-view r "
                         f"{x['last']['cross_view_r']['g09']:.2f}")
    return lines


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--text", type=Path)
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--seeds", type=int, nargs="+", default=list(S.SEEDS))
    p.add_argument("--from-json", action="store_true", help="Only rewrite the text from an existing OUT_JSON")
    a = p.parse_args(argv)
    S.ARMS = ("b80",)
    if a.from_json:
        report = json.loads(a.out.read_text())
    else:
        report = S.score(a.out, a.folder, a.seeds, a.jobs, S.S6.D / "runs", described=False)
    text = "\n".join(lines_b80(report))
    print(text)
    if a.text:
        a.text.write_text(text + "\n")


if __name__ == "__main__":
    sys.exit(main())

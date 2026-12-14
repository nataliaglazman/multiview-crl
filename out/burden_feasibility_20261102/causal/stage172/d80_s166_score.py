"""Stage 172, a described check of D80 seed 166 (the user's OK, 10 Dec 18:52), with no rule changes: its own-part reads
at 40,000 and 80,000 steps, beside B80 seed 166's when that run's four exports exist. It runs score.py's code
unchanged, with seeds [166], ARMS set to the arms whose exports are all here, and no described part. No rule is read
from one seed (each needs five runs); the full scoring of all ten runs is the record.

    python d80_s166_score.py score OUT_JSON EXPORT_DIR [--text TXT] [--jobs 6] [--from-json]
(The "score" word keeps "score.py score" in the command line, which the other watchers' waits look for.)
"""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import score as S  # noqa: E402

SEED = "166"


def lines(report):
    step_a = json.loads(S.S6.STEP_A.read_text())
    ents = report["entries"]
    out = [f"stage 172, a described check of seed {SEED} (score.py's reads; no rule is read from one seed): "
           "40,000 -> 80,000 steps"]
    for arm in report["arms"]:
        r = report["arms"][arm][SEED]
        must = {step: " ".join(f"{k}{'' if r[h][k] else '!'}" for k in ents if k.split("|")[1] in S.S6.MUST)
                for step, h in (("40,000", "held_40000"), ("80,000", "held"))}
        out.append(f"  {arm.upper()}: held {r['held_40000_n']} -> {r['held_n']} of {len(ents)} (floor "
                   f"{r['floor_held_n']}); passes {r['passes_40000']} -> {r['passes']}; must at 40,000: "
                   f"{must['40,000']}; at 80,000: {must['80,000']}")
        per = "; ".join(f"{f} {S.factor_held(r['held_40000'], f)} -> {S.factor_held(r['held'], f)}" for f in S.FACTORS)
        out.append(f"    held per factor: {per}")
        sh = "; ".join(f"{f} {r['shares_40000'][f]:.2f} -> {r['shares'][f]:.2f}" for f in S.FACTORS)
        g = (f"{S.share(r['reads']['at40000'], step_a, S.G09_BURDEN):.2f} -> "
             f"{S.share(r['reads']['trained'], step_a, S.G09_BURDEN):.2f}")
        out.append(f"    share of u (median over a factor's entries): {sh}; {S.G09_BURDEN}: {g}")
        out.append(f"    width {S.S7.run_width(r['width_40000']):.2f} -> {S.S7.run_width(r['width']):.2f}; shift drop "
                   f"at 80,000 {r['drop']:+.3f}")
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("out", type=Path)
    s.add_argument("folder", type=Path)
    s.add_argument("--text", type=Path)
    s.add_argument("--jobs", type=int, default=6)
    s.add_argument("--from-json", action="store_true", help="Only rewrite the text from an existing OUT_JSON")
    a = p.parse_args(argv)
    arms = tuple(arm for arm in ("d80", "b80")
                 if all(S.export_path(a.folder, arm, int(SEED), k).exists() for k in S.KINDS))
    if "d80" not in arms:
        raise SystemExit(f"D80 seed {SEED}'s four exports are not all in {a.folder}")
    S.ARMS = arms
    if a.from_json:
        report = json.loads(a.out.read_text())
    else:
        report = S.score(a.out, a.folder, [int(SEED)], a.jobs, S.S6.D / "runs", described=False)
    text = "\n".join(lines(report))
    print(text)
    if a.text:
        a.text.write_text(text + "\n")


if __name__ == "__main__":
    sys.exit(main())

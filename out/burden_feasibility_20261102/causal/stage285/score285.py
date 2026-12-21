"""Stage 285's verdicts (rules: causal/stage285/NOTES.md, 21 Dec 08:25). The heads run with stage 275's scorer
(score275.py heads, run271 unchanged); this file reads the results. Labels only score.
    python score285.py rules READS_JSON HEADS_DIR [--logs DIR] [--summary TXT]
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
S275 = HERE.parent / "stage275"
sys.path.insert(0, str(S275))
sys.path.insert(0, str(HERE.parent / "stage271"))
import score275 as S5  # noqa: E402

K = S5.K
SEEDS = S5.SEEDS
G09_IN = ("brain", "ventricle", "burden", "lr")  # g09's step-A entries that are in (checked in step_a_g09)
TRAINS, NOT_TRAINS, NEED = 1, 3, 4
PREFIX = {
    "285": "ssl_geo16pb_untied_nores_nb1999_t104_causal_nofield_fixedpos_codebatch_c8x16_40k_a100",
    "275": "ssl_geo16pb_untied_nores_t104_causal_nofield_fixedpos_codebatch_c8x16_40k_a100",
}


def step_a_g09():
    scan = S5.step_a_status()["g09"]
    return tuple(K.NAMES[j] for j in range(len(K.NAMES)) if scan[j] == "in")


def g09_missing(block_reads):
    st = K.status_from_reads(block_reads["g09"])
    return [f for f in G09_IN if st[K.NAMES.index(f)] == "out"]


def verdict_g(counts):
    if sum(c <= TRAINS for c in counts) >= NEED:
        return "g09's block trains with random batches"
    if sum(c >= NOT_TRAINS for c in counts) >= NEED:
        return "it does not"
    return "unresolved"


def record_cross_view(log):
    """The last training record's cross-view r per block, or None."""
    if not Path(log).exists():
        return None
    last = None
    for line in open(log, errors="replace"):
        m = re.search(r"cross-view r ((?:-?[\d.]+ ?){16})", line)
        if m and "best factor" in line:
            last = [float(x) for x in m.group(1).split()]
    return last


def without_g09(heads_dir, arm, flags, truths):
    """Amendment 1: the shares over the pairs without g09 (the pair names from head seed 0's record)."""
    import score271 as S

    names = S.load(heads_dir, arm, "H", 0)["pairs"]
    keep = [k for k, pair in enumerate(names) if "g09" not in pair]
    return S.shares([flags[k] for k in keep], [truths[k] for k in keep])


def rules(reads_json, heads_dir, logs=None, summary=None):
    import score271 as S

    assert step_a_g09() == G09_IN, step_a_g09()
    lines, report = [], {}
    say = lines.append
    say("stage 285: stage 275 with random batches (rules: NOTES.md, 21 Dec 08:25)")
    scan = S5.step_a_status()
    reads = json.loads(Path(reads_json).read_text())["reads"]
    r275 = json.loads((S275 / "run" / "code_reads.json").read_text())["reads"]
    r171 = json.loads((S5.S271 / "known" / "code_reads.json").read_text())["reads"]
    gm, extras = [], []
    for s in SEEDS:
        m = g09_missing(reads[str(s)])
        gm.append(len(m))
        st = {c: K.status_from_reads(reads[str(s)][c]) for c in K.PARCELS}
        ex, mi = S5.extra_missing(st, scan)
        extras.append(len(ex))
        mi275 = S5.extra_missing({c: K.status_from_reads(r275[str(s)][c]) for c in K.PARCELS}, scan)[1]
        report[f"seed_{s}"] = {"g09_missing": m, "extra": ex, "missing": mi, "missing_275": len(mi275)}
        say(f"R285g seed {s}: g09 missing {len(m)} {m} (stage 275: {len(g09_missing(r275[str(s)]))}); "
            f"g09 reads lower view " + " ".join(f"{f} {min(reads[str(s)]['g09'][v][K.NAMES.index(f)] for v in K.VIEWS):.2f}"
                                               for f in K.NAMES))
    report["R285g"] = verdict_g(gm)
    say(f"R285g: {report['R285g']}")
    for s, e in zip(SEEDS, extras):
        d = report[f"seed_{s}"]
        say(f"R285a seed {s}: extra {e} {dict(Counter(f for _, f in d['extra']))}; described: missing "
            f"{len(d['missing'])} {d['missing']} (stage 275: {d['missing_275']})")
    report["R285a"] = S5.verdict_a(extras).replace("they still hold", "they hold")
    say(f"R285a: {report['R285a']}")
    for f in range(len(K.NAMES)):
        lo = lambda r, c: min(r[c]["T1"][f], r[c]["FLAIR"][f])  # noqa: E731
        med = [np.median([[lo(src[str(s)], c) for c in K.PARCELS] for s in SEEDS], 0) for src in (reads, r275, r171)]
        say(f"   described {K.NAMES[f]}: lower view per parcel, median over seeds, new / stage 275 / stage 171: "
            + " ".join(f"{c} {a:.2f}/{b:.2f}/{d:.2f}" for c, a, b, d in zip(K.PARCELS, *med)))
    if logs:
        for s in SEEDS:
            new = record_cross_view(Path(logs) / f"{PREFIX['285']}_s{s}.log")
            old = record_cross_view(Path(logs) / f"{PREFIX['275']}_s{s}.log")
            if new and old:
                say(f"   described cross-view r at the last record, seed {s}, new / stage 275: "
                    + " ".join(f"{c} {a:.2f}/{b:.2f}" for c, a, b in zip(K.PARCELS, new, old)))
    per_seed = []
    for s in SEEDS:
        got = S.recovered_pairs(heads_dir, f"C{s}", "H")
        if got is None:
            continue
        a_all, a_u, n_r, n_u = S.shares(*got)
        per_seed.append((a_all, a_u))
        o5 = S.shares(*S.recovered_pairs(S275 / "run" / "heads", f"C{s}", "H"))[:2]
        o1 = S.shares(*S.recovered_pairs(S5.S271 / "run", f"C{s}", "H"))[:2]
        say(f"R285b seed {s}: a_all {a_all:.3f} ({n_r} readable), a_U {a_u:.3f} ({n_u} with U); described: stage 275 "
            f"{o5[0]:.3f} / {o5[1]:.3f}, stage 271 {o1[0]:.3f} / {o1[1]:.3f}")
        w_all, w_u, w_r, w_n = without_g09(heads_dir, f"C{s}", *got)
        say(f"   described without g09's pairs (amendment 1): a_all {w_all:.3f} ({w_r}), a_U {w_u:.3f} ({w_n})")
        for m2 in ("I", "F"):
            g2 = S.recovered_pairs(heads_dir, f"C{s}", m2)
            if g2 is not None:
                b_all, b_u = S.shares(*g2)[:2]
                say(f"   described {m2} seed {s}: a_all {b_all:.3f}, a_U {b_u:.3f}")
        say(f"   described H seed {s}: {json.dumps(S.breakdown(heads_dir, f'C{s}', 'H'))}")
    if len(per_seed) == len(SEEDS):
        report["R285b"] = S.verdict_shares(per_seed, ("the heads recover the codes' intersections", "they do not"))
        say(f"R285b: {report['R285b']}")
    text = "\n".join(lines) + "\n"
    print(text)
    if summary:
        Path(summary).write_text(text)
        Path(summary).with_suffix(".json").write_text(json.dumps(report, indent=1, default=str))
    return report


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="what", required=True)
    r = sub.add_parser("rules")
    r.add_argument("reads")
    r.add_argument("heads_dir")
    r.add_argument("--logs")
    r.add_argument("--summary")
    a = p.parse_args()
    rules(a.reads, a.heads_dir, a.logs, a.summary)


if __name__ == "__main__":
    main()

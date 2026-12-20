"""Stage 275's pairwise run and verdicts (rules: causal/stage275/NOTES.md). Labels only score.
    python score275.py heads INPUT_DIR READS_JSON OUT_DIR [--jobs 12] [--device cuda]   stage 271's H (and I, F) on the
                                                                                          new codes, run271 unchanged
    python score275.py rules READS_JSON HEADS_DIR [--summary TXT]
"""
import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
S271 = HERE.parent / "stage271"
sys.path.insert(0, str(S271))
import core271 as K  # noqa: E402

SEEDS = (166, 167, 168, 169, 170)
LOCAL, NOT_LOCAL, NEED = 2, 6, 4


def step_a_status():
    a = json.loads(K.STEP_A.read_text())
    return {c: K.status_from_reads({v: [a["regions"][c][v]["unique"][f] for f in K.NAMES] for v in K.VIEWS})
            for c in K.PARCELS}


def extra_missing(block_status, scan_status):
    """extra: out in step A, in in the block; missing: in in step A, out in the block. Lists of (parcel, factor)."""
    extra = [(c, K.NAMES[j]) for c in K.PARCELS for j in range(len(K.NAMES))
             if scan_status[c][j] == "out" and block_status[c][j] == "in"]
    missing = [(c, K.NAMES[j]) for c in K.PARCELS for j in range(len(K.NAMES))
               if scan_status[c][j] == "in" and block_status[c][j] == "out"]
    return extra, missing


def verdict_a(extras):
    if sum(e <= LOCAL for e in extras) >= NEED:
        return "the blocks hold only what their scans show"
    if sum(e >= NOT_LOCAL for e in extras) >= NEED:
        return "they still hold more than their scans show"
    return "unresolved"


def heads(inputs, reads, out, jobs, device):
    import run271 as R

    R.INPUTS = Path(inputs)
    known = Path(out) / "truth"
    known.mkdir(parents=True, exist_ok=True)
    shutil.copy(reads, known / "code_reads.json")
    R.KNOWN = known
    cache = S271 / "run" / "residuals.npz"
    if cache.exists() and not (Path(out) / "residuals.npz").exists():
        shutil.copy(cache, Path(out) / "residuals.npz")  # the same targets' kernel fits, stage 271's
    R.run([f"C{s}" for s in SEEDS], ["H", "I", "F"], list(R.HEAD_SEEDS), out, jobs, device)


def rules(reads_json, heads_dir, summary=None):
    import score271 as S

    lines, report = [], {}
    say = lines.append
    say("stage 275: parcel encoders without the residual channel (rules: NOTES.md, 20 Dec 12:40)")
    scan = step_a_status()
    reads = json.loads(Path(reads_json).read_text())["reads"]
    old = json.loads((S271 / "known" / "code_reads.json").read_text())["reads"]
    extras = []
    for s in SEEDS:
        st = {c: K.status_from_reads(reads[str(s)][c]) for c in K.PARCELS}
        ex, mi = extra_missing(st, scan)
        ex_old, mi_old = extra_missing({c: K.status_from_reads(old[str(s)][c]) for c in K.PARCELS}, scan)
        extras.append(len(ex))
        report[f"seed_{s}"] = {"extra": ex, "missing": mi, "extra_171": len(ex_old), "missing_171": len(mi_old)}
        say(f"R275a seed {s}: extra {len(ex)} {dict(Counter(f for _, f in ex))} (stage 171: {len(ex_old)}); "
            f"described: missing {len(mi)} {mi} (stage 171: {len(mi_old)})")
    report["R275a"] = verdict_a(extras)
    say(f"R275a: {report['R275a']}")
    for f in range(len(K.NAMES)):
        lo = lambda r, c: min(r[c]["T1"][f], r[c]["FLAIR"][f])  # noqa: E731
        new = np.median([[lo(reads[str(s)], c) for c in K.PARCELS] for s in SEEDS], 0)
        was = np.median([[lo(old[str(s)], c) for c in K.PARCELS] for s in SEEDS], 0)
        say(f"   described {K.NAMES[f]}: lower view per parcel, median over seeds, new / stage 171: "
            + " ".join(f"{c} {n:.2f}/{w:.2f}" for c, n, w in zip(K.PARCELS, new, was)))
    per_seed = []
    for s in SEEDS:
        got = S.recovered_pairs(heads_dir, f"C{s}", "H")
        if got is None:
            continue
        a_all, a_u, n_r, n_u = S.shares(*got)
        per_seed.append((a_all, a_u))
        old_got = S.recovered_pairs(S271 / "run", f"C{s}", "H")
        o_all, o_u = S.shares(*old_got)[:2]
        say(f"R275b seed {s}: a_all {a_all:.3f} ({n_r} readable), a_U {a_u:.3f} ({n_u} with U); described: stage 271 "
            f"{o_all:.3f} / {o_u:.3f}")
        for m2 in ("I", "F"):
            g2 = S.recovered_pairs(heads_dir, f"C{s}", m2)
            if g2 is not None:
                b_all, b_u = S.shares(*g2)[:2]
                say(f"   described {m2} seed {s}: a_all {b_all:.3f}, a_U {b_u:.3f}")
        b = S.breakdown(heads_dir, f"C{s}", "H")
        say(f"   described H seed {s}: {json.dumps(b)}")
    if len(per_seed) == len(SEEDS):
        report["R275b"] = S.verdict_shares(per_seed, ("the heads recover the codes' intersections", "they do not"))
        say(f"R275b: {report['R275b']}")
    text = "\n".join(lines) + "\n"
    print(text)
    if summary:
        Path(summary).write_text(text)
        Path(summary).with_suffix(".json").write_text(json.dumps(report, indent=1, default=str))
    return report


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="what", required=True)
    h = sub.add_parser("heads")
    h.add_argument("inputs")
    h.add_argument("reads")
    h.add_argument("out")
    h.add_argument("--jobs", type=int, default=12)
    h.add_argument("--device", default="cuda")
    r = sub.add_parser("rules")
    r.add_argument("reads")
    r.add_argument("heads_dir")
    r.add_argument("--summary")
    a = p.parse_args()
    if a.what == "heads":
        heads(a.inputs, a.reads, a.out, a.jobs, a.device)
    else:
        rules(a.reads, a.heads_dir, a.summary)


if __name__ == "__main__":
    main()

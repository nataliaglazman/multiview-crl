"""Stage 195 (rules in causal/stage195/NOTES.md, written 13 Dec 00:11 before any code or result): in the synthetic
data, do the warp stretch maps read the ADNI-sized temporal and thickness factors (R195)? Stage 145's step A readout
on the maps: stage 137's crops at revision 1, 64 components fitted on the 2,000 training maps, kernel R2 on the test
subjects, each arm on its own test subjects with its own factors (as stage 194's A1). One view (T1).

    python score195.py OUT.json --maps DIR [--jobs 8]      DIR/s0 ... (stretch195.py register, one per arm)
    python score195.py rules OUT.json [--summary TXT]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "stage137"), str(HERE.parent / "stage194")]
import crop_gate as G  # noqa: E402
import score194 as S4  # noqa: E402

ARMS = {a: S4.ARMS[a] for a in ("s0", "s1", "a4", "a16", "s3")}
LABELS = {a: S4.LABELS[a] for a in ARMS}
PAIRS = S4.PAIRS
LINE, BRAIN_CHECK, FLOORED_MAX = 0.10, 0.50, 0.001
KEY = "jac"
INTENSITY = HERE.parent / "stage194" / "score.json"


def read_crop(maps, crop, tg, factors):
    """One crop of one arm's stretch maps: stage 145's features on the test subjects, read against `tg`; and whether
    every map is finite inside the crop."""
    import os

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    G.BANK = Path(maps)
    mask = G.masks(revision=1)[crop]
    finite = all(bool(np.isfinite(np.asarray(np.load(Path(maps) / f"{s}_{KEY}.npy", mmap_mode="r")[:, mask],
                                             np.float32)).all()) for s in ("train", "test"))
    feats = G.crop_features(KEY, mask, "test")
    reads = {f: {k: G.kernel_r2(feats, tg[f][k]) for k in ("raw", "own")} for f in factors}
    return reads, finite


def get(reads, arm, crop, factor, kind="own"):
    return reads[arm][crop][factor][kind]


def thickness(reads, arm, kind="own"):
    return max(get(reads, arm, "T", "thickness", kind), get(reads, arm, "C", "thickness", kind))


def verdict(reads, arm="s1"):
    t, c = get(reads, arm, "T", "temporal") >= LINE, thickness(reads, arm) >= LINE
    if t and c:
        return "they recover ADNI-sized anatomy"
    if t or c:
        return f"partly ({'temporal' if t else 'thickness'})"
    return "they do not"


def intensity_reads():
    """Stage 194's intensity reads of the same pairs: the T1 view and the lower view, own and raw."""
    rep = json.loads(INTENSITY.read_text())["reads"]
    out = {}
    for a in ARMS:
        for c, f in PAIRS:
            r = rep[a][c]
            out.setdefault(a, {})[f"{c}-{f}"] = {
                "t1_own": r["T1"][f]["own"], "lower_own": min(r[v][f]["own"] for v in G.VIEWS),
                "t1_raw": r["T1"][f]["raw"]}
    return out


def score(out, maps_dir, jobs):
    from joblib import Parallel, delayed

    maps = {a: Path(maps_dir) / a for a in ARMS}
    for a, d in maps.items():
        meta = json.loads((d / "bank194.json").read_text())
        if (meta["amp"], meta["nuisance"]) != ARMS[a]:
            raise SystemExit(f"{d} holds the bank with A = {meta['amp']}, K = {meta['nuisance']}, not {ARMS[a]}")
    report = {"stage": 195, "arms": {a: {"amp": A, "nuisance": K} for a, (A, K) in ARMS.items()}, "checks": {}}
    report["redrawn"] = S4.redrawn_rows(maps)
    report["quality"] = {a: json.loads((d / "stretch195.json").read_text()) for a, d in maps.items()}
    by_crop = {}
    for crop, factor in PAIRS:
        by_crop.setdefault(crop, []).append(factor)
    by_crop["C"] = ["brain"] + by_crop["C"]  # the check: brain size from C
    factors = [f for f in G.NAMES if any(f in fs for fs in by_crop.values())]
    zs = {a: np.load(d / "test_zc.npy")[:, G.COLUMNS].astype(np.float64) for a, d in maps.items()}
    own_of = {a: a if report["redrawn"][a] else "s0" for a in ARMS}
    need = [a for a in ARMS if own_of[a] == a]
    parts = Parallel(n_jobs=jobs, backend="loky")(
        delayed(S4.own_part)(zs[a], G.NAMES.index(f)) for a in need for f in factors)
    own = dict(zip([(a, f) for a in need for f in factors], parts))
    tg = {a: {f: {"raw": zs[a][:, G.NAMES.index(f)], "own": own[(own_of[a], f)]} for f in factors} for a in ARMS}
    tasks = [(a, c) for a in ARMS for c in by_crop]
    rows = Parallel(n_jobs=jobs, backend="loky")(delayed(read_crop)(maps[a], c, tg[a], by_crop[c]) for a, c in tasks)
    reads, finite = {}, {}
    for (a, c), (r, ok) in zip(tasks, rows):
        reads.setdefault(a, {})[c] = r
        finite[f"{a}-{c}"] = ok
    report["reads"] = reads
    report["checks"]["finite"] = all(finite.values())
    report["checks"]["brain_raw_C_s0"] = get(reads, "s0", "C", "brain", "raw")
    report["intensity_194"] = intensity_reads()

    def stop(reason):
        report["stopped"] = reason
        Path(out).write_text(json.dumps(report, indent=1) + "\n")
        raise SystemExit(f"stage 195 stops: {reason}")

    if not report["checks"]["finite"]:
        stop(f"a stretch map is not finite inside a crop: {[k for k, ok in finite.items() if not ok]}")
    floored = {a: sum(q[sp]["floored_voxels"] for sp in ("train", "test")) /
               sum(q[sp]["brain_voxels"] for sp in ("train", "test")) for a, q in report["quality"].items()}
    report["checks"]["floored_fraction"] = floored  # amendment A2: folds set to the floor, as a share of brain voxels
    if max(floored.values()) >= FLOORED_MAX:
        stop(f"too many folded voxels (needs under {FLOORED_MAX:.1%} of brain voxels in every arm): {floored}")
    print(f"S0: brain size read from the stretch maps in C, raw {report['checks']['brain_raw_C_s0']:.3f}", flush=True)
    if report["checks"]["brain_raw_C_s0"] < BRAIN_CHECK:
        stop(f"the stretch maps do not track brain size in S0 (raw {report['checks']['brain_raw_C_s0']:.3f})")
    report["r195"] = {"temporal_own": {a: get(reads, a, "T", "temporal") for a in ARMS},
                      "thickness_own": {a: thickness(reads, a) for a in ARMS}, "verdict": verdict(reads)}
    Path(out).write_text(json.dumps(report, indent=1) + "\n")
    print("R195:", report["r195"]["verdict"], flush=True)
    return report


def rules(path, summary=None):
    rep = json.loads(Path(path).read_text())
    if "stopped" in rep:
        text = f"== Stage 195: stopped: {rep['stopped']}\n"
    else:
        reads, ints, q = rep["reads"], rep["intensity_194"], rep["quality"]
        lines = [
            "== Stage 195: synthetic factors read from warp stretch maps (log Jacobian of a nonlinear registration to "
            "one template; stage 145's crop readout, kernel R2, one view)",
            f"-- checks: every map finite in every crop; folded voxels at most "
            f"{max(rep['checks']['floored_fraction'].values()):.4%} of brain voxels (needs under {FLOORED_MAX:.1%}); "
            f"S0 brain size from C, raw {rep['checks']['brain_raw_C_s0']:.2f} (needs {BRAIN_CHECK:.2f}); redrawn test "
            f"subjects {rep['redrawn']}",
            "-- registration: median correlation with the template inside its brain, unwarped -> warped (test scans)",
        ]
        for a in ARMS:
            lines.append(f"   {LABELS[a]:20s} {q[a]['test']['corr_before']:.3f} -> {q[a]['test']['corr_after']:.3f}")
        lines.append("-- own part from the stretch maps (raw); stage 194's intensity own part, T1 view / lower view, "
                     "below each")
        lines.append(f"   {'arm':20s}" + "".join(f"{c + '-' + f:>18s}" for c, f in PAIRS))
        for a in ARMS:
            lines.append(f"   {LABELS[a]:20s}" + "".join(
                f"{get(reads, a, c, f):+9.2f} ({get(reads, a, c, f, 'raw'):+.2f})" for c, f in PAIRS))
            lines.append(f"   {'  intensity (194)':20s}" + "".join(
                f"{ints[a][c + '-' + f]['t1_own']:+11.2f}/{ints[a][c + '-' + f]['lower_own']:+.2f}" for c, f in PAIRS))
        r = rep["r195"]
        lines.append(f"rule R195 (S1): temporal {r['temporal_own']['s1']:+.2f}, thickness "
                     f"{r['thickness_own']['s1']:+.2f}"
                     f" (line {LINE:.2f})")
        lines.append(f"rule R195: {r['verdict']}")
        text = "\n".join(lines) + "\n"
    if summary:
        Path(summary).write_text(text)
    print(text, end="")
    return text


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "rules":
        p = argparse.ArgumentParser()
        p.add_argument("cmd")
        p.add_argument("report")
        p.add_argument("--summary")
        a = p.parse_args()
        rules(a.report, a.summary)
        return
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out")
    p.add_argument("--maps", required=True)
    p.add_argument("--jobs", type=int, default=8)
    a = p.parse_args()
    score(a.out, a.maps, a.jobs)


if __name__ == "__main__":
    main()

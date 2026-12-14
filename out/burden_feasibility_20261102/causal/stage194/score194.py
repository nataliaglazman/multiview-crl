"""Stage 194 (rules in causal/stage194/NOTES.md, written 12 Dec 22:11 before any code or result): in the synthetic
data, do ADNI-sized temporal and thickness factors (S1), the generator's nuisance fields (S2), or both (S3) bring the
crops' own-part reads down to ADNI's level (R194)? Stage 145's step A readout, unchanged: stage 137's crops at
revision 1, 64 components fitted on the training subjects, kernel R2 on the test subjects, the lower view.

    python score194.py OUT.json --banks DIR [--jobs 8]      the banks: DIR/s0 ... (build194.py, one per arm)
    python score194.py rules OUT.json [--summary TXT]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "stage137"))
import crop_gate as G  # noqa: E402

STORED = D / "bank_causal_nofield_fixedpos"
FACTOR_MAP = HERE.parent / "stage145" / "factor_map.json"
ARMS = {  # name: (amplitude A on temporal and thickness, nuisance K)
    "s0": (1.0, 0.0), "s1": (1 / 32, 0.0), "s2": (1.0, 1.0), "s3": (1 / 32, 1.0),
    "a4": (1 / 4, 0.0), "a16": (1 / 16, 0.0), "k3": (1.0, 3.0),
}
LABELS = {"s0": "S0 main bank", "s1": "S1 small effects", "s2": "S2 more variation", "s3": "S3 both",
          "a4": "A = 1/4", "a16": "A = 1/16", "k3": "K = 3"}
AMPLITUDE = ("s0", "a4", "a16", "s1")
PAIRS = (("T", "temporal"), ("T", "thickness"), ("C", "thickness"), ("V", "ventricle"), ("L", "burden"))
UNTOUCHED = (("V", "ventricle"), ("L", "burden"))
LINE, PARITY, UNTOUCHED_TOL = 0.10, 0.02, 0.05
AMPLITUDE_UNITS = {"temporal": 0.12, "thickness": 0.06}  # the renderer's amplitudes, in its [-1, 1] coordinates
VOXELS_PER_UNIT = (64 - 1) / 2
ADNI = {"temporal": ("MT", "MTL", 0.04), "thickness": ("CX", "THICK", 0.01), "ventricle": ("V", "VENT", 0.13),
        "burden": ("PV", "WMH", 0.06)}  # stage 156's step A, own part, lower view


def edges(amp):
    """Each shrunk factor's largest edge movement, in voxels."""
    return {f: round(a * amp * VOXELS_PER_UNIT, 3) for f, a in AMPLITUDE_UNITS.items()}


def same_as_stored(bank, stored=STORED, prefix=False):
    """The bank's training and test scans and factors equal the stored main bank's (prefix: its first rows only)."""
    for split in ("train", "test"):
        for key in ("t1_04", "flair", "zc"):
            a = np.load(Path(bank) / f"{split}_{key}.npy", mmap_mode="r")
            b = np.load(Path(stored) / f"{split}_{key}.npy", mmap_mode="r")
            if (not prefix and a.shape != b.shape) or a.shape[1:] != b.shape[1:] or len(a) > len(b):
                return False
            for s in range(0, len(a), 100):
                e = min(s + 100, len(a))
                if not np.array_equal(np.asarray(a[s:e]), np.asarray(b[s:e])):
                    return False
    return True


def redrawn_rows(banks):
    """Each arm's count of test rows whose factor values differ from S0's (subjects the generator redrew)."""
    z0 = np.load(Path(banks["s0"]) / "test_zc.npy")
    out = {}
    for arm, bank in banks.items():
        z = np.load(Path(bank) / "test_zc.npy")
        if z.shape != z0.shape:
            raise SystemExit(f"arm {arm} holds {len(z)} test subjects, S0 {len(z0)}")
        out[arm] = int((~(z == z0).all(1)).sum())
    return out


def own_part(z, j, seed=0):
    """Stage 145's own part of factor j: the factor minus its cross-fitted kernel-ridge prediction from the other six
    (its unique_parts, one column)."""
    others = [k for k in range(z.shape[1]) if k != j]
    return G.residual(z[:, j], z[:, others], seed=seed)


def read_crop(bank, crop, view, tg, factors):
    """One crop and view of one bank: stage 145's features on the test subjects, read against `tg`; and the crop's
    voxel variance over the test subjects (mean over voxels)."""
    import os

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    G.BANK = Path(bank)
    mask = G.masks(revision=1)[crop]
    feats = G.crop_features(G.VIEWS[view], mask, "test")
    reads = {f: {k: G.kernel_r2(feats, tg[f][k]) for k in ("raw", "own")} for f in factors}
    held = np.load(Path(bank) / f"test_{G.VIEWS[view]}.npy", mmap_mode="r")
    variance = float(np.asarray(held[:, mask], np.float32).var(0).mean())
    return reads, variance


def lower(reads, arm, crop, factor, kind="own"):
    return min(reads[arm][crop][v][factor][kind] for v in G.VIEWS)


def thickness(reads, arm, kind="own"):
    return max(lower(reads, arm, "T", "thickness", kind), lower(reads, arm, "C", "thickness", kind))


def matches(reads, arm):
    """R194: an arm matches ADNI when temporal (T) and thickness (the better crop) both read below the line."""
    return lower(reads, arm, "T", "temporal") < LINE and thickness(reads, arm) < LINE


def verdict(reads):
    s1, s2, s3 = (matches(reads, a) for a in ("s1", "s2", "s3"))
    if s1 and s2:
        return "either alone suffices"
    if s1:
        return "effect size alone suffices"
    if s2:
        return "other variation alone suffices"
    if s3:
        return "both together"
    return "neither, at these settings"


def parity(reads_all):
    """S0 (all its test subjects) against stage 145's factor map: the largest difference per pair, raw and own."""
    ref = json.loads(FACTOR_MAP.read_text())["regions"]
    out = {}
    for crop, factor in PAIRS:
        for kind, key in (("raw", "raw"), ("own", "unique")):
            out[f"{crop}-{factor} {kind}"] = max(abs(reads_all[crop][v][factor][kind] - ref[crop][v][key][factor])
                                                 for v in G.VIEWS)
    return out


def score(out, banks_dir, jobs, prefix=False):
    from joblib import Parallel, delayed

    banks = {arm: Path(banks_dir) / arm for arm in ARMS}
    for arm, bank in banks.items():
        meta = json.loads((bank / "bank194.json").read_text())
        if (meta["amp"], meta["nuisance"]) != ARMS[arm]:
            raise SystemExit(f"bank {bank} was built with A = {meta['amp']}, K = {meta['nuisance']}, not {ARMS[arm]}")
    report = {"stage": 194, "arms": {a: {"amp": A, "nuisance": K, "edges_voxels": edges(A)} for a, (A, K) in
                                     ARMS.items()}, "checks": {}}

    def stop(reason):
        report["stopped"] = reason
        Path(out).write_text(json.dumps(report, indent=1) + "\n")
        raise SystemExit(f"stage 194 stops: {reason}")

    report["checks"]["s0_equals_stored"] = same_as_stored(banks["s0"], prefix=prefix)
    print("S0 equals the stored main bank:", report["checks"]["s0_equals_stored"], flush=True)
    if not report["checks"]["s0_equals_stored"]:
        stop("S0 differs from the stored main bank")
    # amendment A1: each arm is read on its own test subjects with its own factors; redrawn subjects are counted
    redrawn = redrawn_rows(banks)
    report["redrawn"] = redrawn
    print(f"test subjects redrawn per arm (factor values differ from S0's): {redrawn}", flush=True)
    by_crop = {}
    for crop, factor in PAIRS:
        by_crop.setdefault(crop, []).append(factor)
    factors = [f for f in G.NAMES if any(f == g for _, g in PAIRS)]
    zs = {a: np.load(banks[a] / "test_zc.npy")[:, G.COLUMNS].astype(np.float64) for a in ARMS}
    own_of = {a: a if redrawn[a] else "s0" for a in ARMS}  # an arm with S0's factors shares S0's own parts
    need = [a for a in ARMS if own_of[a] == a]
    parts = Parallel(n_jobs=jobs, backend="loky")(
        delayed(own_part)(zs[a], G.NAMES.index(f)) for a in need for f in factors)
    own = dict(zip([(a, f) for a in need for f in factors], parts))
    tg = {a: {f: {"raw": zs[a][:, G.NAMES.index(f)], "own": own[(own_of[a], f)]} for f in factors} for a in ARMS}
    tasks = [(a, c, v) for a in ARMS for c in by_crop for v in G.VIEWS]
    rows = Parallel(n_jobs=jobs, backend="loky")(
        delayed(read_crop)(banks[a], c, v, tg[a], by_crop[c]) for a, c, v in tasks)
    reads, variance = {}, {}
    for (a, c, v), (r, var) in zip(tasks, rows):
        reads.setdefault(a, {}).setdefault(c, {})[v] = r
        variance.setdefault(a, {}).setdefault(c, {})[v] = var
    report.update(reads=reads, variance_vs_s0={a: {c: {v: variance[a][c][v] / variance["s0"][c][v] for v in G.VIEWS}
                                                   for c in by_crop} for a in ARMS})
    report["checks"]["parity_145"] = parity(reads["s0"])
    worst = max(report["checks"]["parity_145"].values())
    print(f"S0 against stage 145's factor map: largest difference {worst:.4f}", flush=True)
    if not prefix and worst > PARITY:
        stop(f"S0 does not reproduce stage 145's factor map (largest difference {worst:.3f})")
    untouched = {a: {f"{c}-{f}": lower(reads, a, c, f) - lower(reads, "s0", c, f) for c, f in UNTOUCHED}
                 for a in ("s1", "a4", "a16")}
    report["checks"]["untouched"] = untouched
    if not prefix and max(abs(d) for u in untouched.values() for d in u.values()) > UNTOUCHED_TOL:
        stop(f"an amplitude arm moved V-ventricle or L-burden by more than {UNTOUCHED_TOL}: {untouched}")
    report["r194"] = {
        "matches": {a: matches(reads, a) for a in ("s1", "s2", "s3")},
        "temporal_own": {a: lower(reads, a, "T", "temporal") for a in ARMS},
        "thickness_own": {a: thickness(reads, a) for a in ARMS},
        "verdict": verdict(reads),
    }
    Path(out).write_text(json.dumps(report, indent=1) + "\n")
    print("R194:", report["r194"]["verdict"], flush=True)
    return report


def rules(path, summary=None):
    rep = json.loads(Path(path).read_text())
    if "stopped" in rep:
        text = f"== Stage 194: stopped: {rep['stopped']}\n"
    else:
        reads, ch, arms = rep["reads"], rep["checks"], list(rep["arms"])
        lines = [
            "== Stage 194: synthetic crops' own-part reads (stage 145's step A; kernel R2, lower view) when "
            "temporal and thickness are ADNI-sized (S1), with the generator's nuisance fields (S2), and both (S3)",
            f"-- checks: S0 equals the stored main bank; S0 against stage 145 within "
            f"{max(ch['parity_145'].values()):.3f}; amplitude arms move V and L by at most "
            f"{max(abs(d) for u in ch['untouched'].values() for d in u.values()):.3f}",
            f"-- each arm read on its own test subjects (A1); redrawn, i.e. factor values differ from S0's: "
            f"{rep['redrawn']}",
            "-- own part (raw), lower view; ADNI's matching crop, own part, in the last column",
            f"   {'arm':20s}" + "".join(f"{c + '-' + f:>16s}" for c, f in PAIRS),
        ]
        for a in arms:
            lines.append(f"   {LABELS[a]:20s}" + "".join(
                f"{lower(reads, a, c, f):+7.2f} ({lower(reads, a, c, f, 'raw'):+.2f})" for c, f in PAIRS))
        lines.append("   ADNI (stage 156)    " + "".join(
            f"{ADNI[f][2]:+7.2f} {ADNI[f][0] + '-' + ADNI[f][1]:>8s}" for c, f in PAIRS))
        r = rep["r194"]
        for a in ("s1", "s2", "s3"):
            lines.append(f"rule R194 {LABELS[a]}: temporal {r['temporal_own'][a]:+.2f}, thickness "
                         f"{r['thickness_own'][a]:+.2f} -> {'matches ADNI' if r['matches'][a] else 'does not match'}")
        lines.append(f"rule R194: {r['verdict']}")
        lines.append("-- described")
        lines.append("  reads against A (temporal own, thickness own; largest edge movement in voxels):")
        for a in AMPLITUDE:
            e = rep["arms"][a]["edges_voxels"]
            lines.append(f"    A = {rep['arms'][a]['amp']:<8.4g} temporal {r['temporal_own'][a]:+.2f} (edge "
                         f"{e['temporal']:.2f}), thickness {r['thickness_own'][a]:+.2f} (edge {e['thickness']:.2f})")
        lines.append("  crop voxel variance relative to S0 (T1, FLAIR):")
        for a in arms:
            v = rep["variance_vs_s0"][a]
            lines.append(f"    {LABELS[a]:20s}" + "  ".join(f"{c} {v[c]['T1']:.2f}/{v[c]['FLAIR']:.2f}" for c in v))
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
    p.add_argument("--banks", required=True)
    p.add_argument("--jobs", type=int, default=8)
    a = p.parse_args()
    score(a.out, a.banks, a.jobs)


if __name__ == "__main__":
    main()

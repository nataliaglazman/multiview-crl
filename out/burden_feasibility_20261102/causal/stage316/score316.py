"""Stage 316's scoring (rules: causal/stage316/NOTES.md, written 22 Dec before any code or result). Seed agreement of E's four
longer-trained parcel networks at every kept step with stage 300's functions (seeds300.py, unchanged), the rule, gate S, and the
descriptions. C's codes are stage 286's (step 40,000) and stage 300's export of the same runs at step 20,000.
    python score316.py --codes DIR --logs DIR --out DIR [--workers 6]
Run from the repo root with PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
"""
import os

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(k, "1")
import argparse  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]
sys.path[:0] = [str(D / "causal" / x) for x in ("stage300", "stage271")]
import core271 as K  # noqa: E402
import seeds300 as S  # noqa: E402

A = S.S184
PARCELS = ("g01", "g05", "g10", "g11")
SEEDS = (166, 167, 168)
FIRST, BEFORE, LAST = 20000, 70000, 80000
MOST, PART = 0.75, 0.25  # the rule's lines
NEAR, FLAT = 0.5, 0.1  # finished: this close to C's final loss, or falling by less than this over the last 10,000 steps
SAME, CLOSE = 1e-3, 0.05  # gate S
TAU = 0.1
P = "ssl_aeenc_scanonly_t104_causal_nofield_fixedpos"
CLOG = D / "logs" / "ssl_geo16pb_untied_nores_t104_causal_nofield_fixedpos_codebatch_c8x16_40k_a100_s{}.log"
CODES = {}


def cut(parcel):
    p = int(parcel[1:])
    return slice(8 * p, 8 * p + 8)


def load(folder):
    """CODES[(arm, parcel, seed)] = (2, 1000, 8) test codes; arms: the new runs' steps, "E300", "C20000", "C40000"."""
    rows, train = None, {}
    for s in SEEDS:
        e300 = np.load(D / f"causal/stage300/codes/er_s{s}.npz")
        c20 = np.load(D / f"causal/stage300/codes/r275_step20k_s{s}.npz")
        c40 = np.load(D / f"causal/stage286/codes/r275_s{s}.npz")
        rows = e300["zc_test"] if rows is None else rows
        for z in (e300, c20, c40):
            if not np.array_equal(z["zc_test"], rows):
                raise SystemExit("the stored codes are not on the same test subjects")
        for p in PARCELS:
            for arm, z in (("E300", e300), ("C20000", c20), ("C40000", c40)):
                CODES[(arm, p, s)] = z["code_test"][:, :, cut(p)].astype(np.float64)
            z = np.load(Path(folder) / f"{p}_s{s}.npz")
            if not np.array_equal(z["zc_test"], rows):
                raise SystemExit(f"{p}_s{s}: other test subjects")
            meta = json.loads(str(z["meta"]))
            if not meta["bank"].endswith(p) or int(meta["seed"]) != s:
                raise SystemExit(f"{p}_s{s}: the file is of {meta['bank']} seed {meta['seed']}")
            for step in meta["steps"]:
                CODES[(step, p, s)] = z[f"test_{step}"].astype(np.float64)
                train[(step, p, s)] = z[f"train_{step}"].astype(np.float64)
    return rows, train


def agreement(job):
    """Stage 184's a from one seed's code in one view: to the other seeds (a), its own other view (w), theirs (s)."""
    arm, p, s, v = job
    others = [t for t in SEEDS if t != s]
    keys = [("a", t, v) for t in others] + [("w", s, 1 - v)] + [("s", t, 1 - v) for t in others]
    targets = [S.turned(CODES[(arm, p, t)][u]) for _, t, u in keys]
    fits = A.cross_fit(CODES[(arm, p, s)][v], targets, A.fold_list(len(targets[0])))
    return [(arm, p, what, s, t, A.scores(y, q["kernel"])["a"]) for (what, t, _), (y, q) in zip(keys, fits)]


def read(job):
    """The seven factors' own parts from one block, the weaker view (stage 300's per-parcel reader)."""
    arm, p, s = job
    unique = np.load(K.TARGETS151, allow_pickle=True)["unique"]
    return job, [float(x) for x in np.min([K.kernel_r2_multi(CODES[job][v], unique) for v in range(2)], 0)]


def matching_loss(code):
    """The trainer's loss (each unit standardized over the batch, InfoNCE to the other view, both directions summed) over every
    subject with its 31 nearest neighbours in the code, as its batches are drawn; ``code`` (2, n, units)."""
    from data.cluster_batches import nearest_neighbours

    nn = nearest_neighbours(np.concatenate(list(code), 1), 31)
    idx = np.column_stack([np.arange(len(nn)), nn])
    views = []
    for c in code:
        x = c[idx]
        x = (x - x.mean(1, keepdims=True)) / (x.std(1, ddof=1, keepdims=True) + 1e-6)
        views.append(x / np.maximum(np.linalg.norm(x, axis=2, keepdims=True), 1e-8))
    sims = np.einsum("nik,njk->nij", *views) / TAU
    total = 0.0
    for m in (sims, sims.transpose(0, 2, 1)):
        top = m.max(2, keepdims=True)
        logz = top[..., 0] + np.log(np.exp(m - top).sum(2))
        total += float((logz - np.einsum("nii->ni", m)).mean())
    return total


def losses(folder):
    """Training loss by (network, parcel, seed): {step: value}."""
    out = {}
    for p in PARCELS:
        for s in SEEDS:
            text = (Path(folder) / f"{P}_{p}_codebatch_predict0_c8_80k_s{s}.log").read_text(errors="replace").replace("\0", "")
            out[("E", p, s)] = {int(a): float(b) for a, b in re.findall(r"^step\s+(\d+) global ([\d.]+) ", text, re.M)}
    for s in SEEDS:
        for step, body in re.findall(r"^step\s+(\d+) (g00 .*?) mean", Path(str(CLOG).format(s)).read_text(errors="replace"), re.M):
            words = body.split()
            for name, value in zip(words[::2], words[1::2]):
                if name in PARCELS:
                    out.setdefault(("C", name, s), {})[int(step)] = float(value)
    return out


def loss_at(curves, net, p, step):
    """Mean of the last 500 steps before ``step``, median over seeds."""
    v = [np.mean([x for k, x in curves[(net, p, s)].items() if step - 500 < k <= step]) for s in SEEDS]
    if not np.isfinite(v).all():
        raise SystemExit(f"no loss of {net} {p} near step {step}")
    return float(np.median(v))


def finished(now, before, target):
    return bool(now <= target + NEAR or before - now < FLAT)


def verdict(shares, done):
    m = float(np.median(shares))
    if m >= MOST:
        return m, "unfinished training explains most of it"
    if sum(not x for x in done) >= 2:
        return m, "not settled: E is still unfinished at 80,000 steps"
    return m, "it explains part of it" if m >= PART else "it does not explain it"


def gate_s(new, old):
    """(largest gap in SD between the new codes at 20,000 steps and stage 300's, parcels whose a is within CLOSE)"""
    gap = max(float(np.abs(CODES[(FIRST, p, s)] - CODES[("E300", p, s)]).max() / CODES[("E300", p, s)].std()) for p in PARCELS for s in SEEDS)
    near = [p for p in PARCELS if abs(new[p] - old[p]) <= CLOSE]
    return {"largest_gap_sd": gap, "same_runs": gap <= SAME, "parcels_close": near, "passes": bool(gap <= SAME or len(near) >= 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--codes", required=True)
    ap.add_argument("--logs", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    zc, train = load(a.codes)
    curves = losses(a.logs)
    steps = sorted({k[0] for k in CODES if isinstance(k[0], int)})
    if FIRST not in steps or LAST not in steps:
        raise SystemExit(f"the codes hold steps {steps}")
    arms = steps + ["E300", "C20000", "C40000"]
    with ProcessPoolExecutor(a.workers) as ex:
        rows = [r for part in ex.map(agreement, [(m, p, s, v) for m in arms for p in PARCELS for s in SEEDS for v in range(2)]) for r in part]
        reads = dict(ex.map(read, [(m, p, s) for m in (FIRST, LAST, "C40000") for p in PARCELS for s in SEEDS]))
    pair = {}
    for arm, p, what, s, t, x in rows:
        pair.setdefault((arm, what, p), {}).setdefault((s, t), []).append(x)
    agree = {k: float(np.median([np.mean(v) for v in d.values()])) for k, d in pair.items()}
    with np.load(A.SYN_STYLE) as d:
        style = np.hstack([d["t1"], d["flair"]]).astype(np.float64)[: len(zc)]
    codes = {f"{m}/{p}/{s}": np.stack([S.turned(CODES[(m, p, s)][v]) for v in range(2)]) for m in arms for p in PARCELS for s in SEEDS}
    truth = A.truth_shares(codes, zc[:, K.COLUMNS].astype(np.float64), style, A.fold_list(len(zc)))
    known = {(m, src, p): float(np.median([np.mean([truth[f"{m}/{p}/{s}"][src][w]["kernel"] for w in A.VIEWS]) for s in SEEDS]))
             for m in arms for src in ("content", "style") for p in PARCELS}
    match = {(m, side, p): float(np.median([matching_loss((train if side == "train" else CODES)[(m, p, s)]) for s in SEEDS]))
             for m in steps for side in ("train", "test") for p in PARCELS}

    g = gate_s({p: agree[(FIRST, "a", p)] for p in PARCELS}, {p: agree[("E300", "a", p)] for p in PARCELS})
    end = {p: (loss_at(curves, "E", p, LAST), loss_at(curves, "E", p, BEFORE), loss_at(curves, "C", p, 40000)) for p in PARCELS}
    done = {p: finished(*end[p]) for p in PARCELS}
    share = {p: (agree[(LAST, "a", p)] - agree[(FIRST, "a", p)]) / (agree[("C40000", "a", p)] - agree[(FIRST, "a", p)]) for p in PARCELS}
    middle, reading = verdict(list(share.values()), list(done.values()))
    if not g["passes"]:
        reading = "NOT READ: gate S fails"

    over = lambda table, m, what: float(np.median([table[(m, what, p)] for p in PARCELS]))  # noqa: E731
    out = ["stage 316 (rules: NOTES.md): E's parcel networks trained for 80,000 steps; medians over seeds 166-168",
           f"gate S: new codes at 20,000 steps against stage 300's, largest gap {g['largest_gap_sd']:.1e} SD: "
           + ("the same runs, carried on" if g["same_runs"] else f"not the same runs; a within {CLOSE} in {len(g['parcels_close'])} of 4 parcels")
           + (" (passes)" if g["passes"] else " (FAILS)"), "",
           f"{'parcel':8s}{'a, E 20,000':>13s}{'a, E 80,000':>13s}{'a, C 40,000':>13s}{'gap closed':>12s}{'loss E 80,000':>15s}{'loss C 40,000':>15s}{'E finished':>12s}"]
    out += [f"{p:8s}{agree[(FIRST, 'a', p)]:13.3f}{agree[(LAST, 'a', p)]:13.3f}{agree[('C40000', 'a', p)]:13.3f}{share[p]:12.2f}{end[p][0]:15.2f}{end[p][2]:15.2f}"
            f"{'yes' if done[p] else 'no':>12s}" for p in PARCELS]
    out += ["", f"RULE: median share of the gap closed {middle:.2f}: {reading}", "",
            "Described, medians over the four parcels (a: other seed, same scan; w: own other scan; s: other seed's other scan):",
            f"{'':12s}{'loss':>7s}{'a':>8s}{'w':>8s}{'s':>8s}{'factors':>9s}{'style':>8s}{'match, train':>14s}{'match, test':>13s}"]
    for m in steps + ["C20000", "C40000"]:
        net, step = ("E", m) if isinstance(m, int) else ("C", int(m[1:]))
        out.append(f"{net} {step:<10,d}{np.median([loss_at(curves, net, p, step) for p in PARCELS]):7.2f}{over(agree, m, 'a'):8.3f}{over(agree, m, 'w'):8.3f}"
                   f"{over(agree, m, 's'):8.3f}{over(known, m, 'content'):9.3f}{over(known, m, 'style'):8.3f}"
                   + (f"{over(match, m, 'train'):14.2f}{over(match, m, 'test'):13.2f}" if net == "E" else ""))
    low = {p: min(steps, key=lambda m: match[(m, "test", p)]) for p in PARCELS}
    out += ["step with the lowest matching loss on test subjects: " + ", ".join(f"{p} {m:,d}" for p, m in low.items()), "",
            "What each block reads (own part, weaker view, median over seeds): E at 20,000 / E at 80,000 / C at 40,000"]
    for p in PARCELS:
        cells = [[float(np.median([reads[(m, p, s)][f] for s in SEEDS])) for m in (FIRST, LAST, "C40000")] for f in range(len(K.NAMES))]
        out.append(f"{p}  " + "  ".join(f"{n} " + "/".join(f"{x:.2f}" for x in c) for n, c in zip(K.NAMES, cells)))
    print("\n".join(out))
    (a.out / "score.txt").write_text("\n".join(out) + "\n")
    key = lambda k: "/".join(map(str, k))  # noqa: E731
    (a.out / "score.json").write_text(json.dumps({
        "rule": {"median_share": middle, "reading": reading, "share": share, "finished": done, "loss_end": end}, "gate_s": g,
        "agreement": {key(k): v for k, v in agree.items()}, "pairs": {key(k): {f"{i}->{j}": float(np.mean(v)) for (i, j), v in d.items()} for k, d in pair.items()},
        "known": {key(k): v for k, v in known.items()}, "matching_loss": {key(k): v for k, v in match.items()},
        "reads": {key(k): v for k, v in reads.items()}}, indent=1))


if __name__ == "__main__":
    main()

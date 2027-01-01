"""bends/RULES.md, part B.   OMP_NUM_THREADS=1 py26.sh sim_bends.py JOBS      Simulated people, saved codes, no graphics card."""
import json
import sys
from pathlib import Path

import numpy as np

S = Path(__file__).resolve().parent
C, D = S.parents[1], S.parents[2]
sys.path[:0] = [str(S), str(C / "stage277"), str(C / "stage413")]
import bend418 as B  # noqa: E402

STEPS, SCANS = (2000, 4000, 8000, 12000, 20000), ("t1_04", "flair")
NETS = {f"without the task, seed {s}": C / f"stage413/codes/new_512_{s}_course.npz" for s in (6, 7, 8, 9)} | {"M-own-2, seed 6": S.parent / "m26/codes/own2_6_course.npz"}


def loudest(bank, k=512):
    """The training and new people's scores on the loudest patterns: of T1, of FLAIR, of both joined."""
    x = {(s, v): np.load(f"{bank}/{s}_{v}.npy", mmap_mode="r") for s in ("train", "test") for v in SCANS}
    grams, cross = [np.zeros((2000, 2000)) for _ in SCANS], [np.zeros((1000, 2000)) for _ in SCANS]
    for v, name in enumerate(SCANS):
        for z in range(0, x["train", name].shape[1], 4):
            a, b = (np.asarray(x[s, name][:, z:z + 4], np.float32).reshape(n, -1) for s, n in (("train", 2000), ("test", 1000)))
            on = a.std(0) > 0
            m = a[:, on].mean(0, dtype=np.float64).astype(np.float32)
            a, b = a[:, on] - m, b[:, on] - m
            grams[v] += a @ a.T
            cross[v] += b @ a.T
    out = {}
    for name, g, c in (("T1", grams[0], cross[0]), ("FLAIR", grams[1], cross[1]), ("both", grams[0] + grams[1], cross[0] + cross[1])):
        lam, u = np.linalg.eigh(g)
        lam, u = lam[::-1][:k], u[:, ::-1][:, :k]
        out[name] = u * np.sqrt(lam), c @ (u / np.sqrt(lam))
    return out


def one(x, ys):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        return [B.r2(y, B.folds(x, y)) for y in ys]


def main(jobs):
    import causal_bundle
    import wide413
    from joblib import Parallel, delayed

    names, truth = wide413.truth()
    i = names.index("spot")
    bank = D / "bank_causal_nofield_fixedpos_s302a"
    own = {}
    for s in ("train", "test"):
        z = np.load(bank / f"{s}_zc.npy").astype(np.float64)
        own[s] = np.insert(np.asarray(causal_bundle.own_noise(z, str(bank), [0, 1, 2, 5, 6, 7, 8]), float), 3, z[:, 3], 1)
    if np.abs(own["test"] - truth).max() > 1e-4 or i != 3:
        raise SystemExit("A CHECK FAILS: other own parts")
    pat = loudest(str(bank) + "_quiet398")
    print("patterns made", flush=True)
    rest = [j for j in range(8) if j != i]
    ways = {"(i) true factors": B.targets(own["train"][:, rest], own["test"][:, rest]), "(ii) loudest patterns": B.targets(*(x[:, :10] for x in pat["both"]))}
    spot = own["test"][:, [i]]
    keys, ys, w = [], [spot] + [q for t in ways.values() for q in (t[1], t[3])], np.random.default_rng(0).permutation(1000)
    todo = []
    for n, f in NETS.items():
        with np.load(f) as h:
            for q in STEPS:
                for v in range(2):
                    x = h[f"test_{q}"][v]
                    if x.shape != (1000, 512) or not np.isfinite(x).all():
                        raise SystemExit("A CHECK FAILS: codes")
                    keys.append((n, q, v)), todo.append(x)
    keys.append(("shuffled", 20000, 0)), todo.append(todo[8][w])
    got = dict(zip(keys, Parallel(n_jobs=jobs)(delayed(one)(x, ys) for x in todo)))
    if max(got["shuffled", 20000, 0][k].mean() for k in (2, 4)) > .02:
        raise SystemExit("A CHECK FAILS: shuffled people")
    mean = lambda n, q, k: float(np.mean([got[n, q, v][k].mean() for v in range(2)]))
    lines, js, four = [], {}, list(NETS)[:4]
    for n in NETS:
        for q in STEPS:
            js[f"{n} | {q}"] = [mean(n, q, k) for k in range(5)]
            lines.append(f"{n}, step {q:>6,}: spot {mean(n, q, 0):+.3f} | (i) loud {mean(n, q, 1):.3f} bends {mean(n, q, 2):+.3f} | (ii) loud {mean(n, q, 3):.3f} bends {mean(n, q, 4):+.3f} | bends T1, FLAIR: (i) " + ", ".join(f"{got[n, q, v][2].mean():+.3f}" for v in range(2)) + "; (ii) " + ", ".join(f"{got[n, q, v][4].mean():+.3f}" for v in range(2)))
    falls = sum(mean(n, 20000, 0) < mean(n, 2000, 0) for n in four)
    verdict = []
    for w_, k in (("(i)", 2), ("(ii)", 4)):
        grow = sum(mean(n, 20000, k) > mean(n, 2000, k) for n in four)
        a, b = mean(list(NETS)[4], 20000, k), float(np.mean([mean(n, 20000, k) for n in four]))
        ok1, ok2 = grow == 4 and falls == 4, a < b
        verdict.append((ok1, ok2))
        lines.append(f"{w_}: PREDICTION 1 {'HOLDS' if ok1 else 'FAILS'} (bends grow in {grow} of 4, spot falls in {falls} of 4); PREDICTION 2 {'HOLDS' if ok2 else 'FAILS'} (M-own-2 {a:+.3f}, the four {b:+.3f})")
    lines.append(f"BOTH WAYS: PREDICTION 1 {'HOLDS' if all(v[0] for v in verdict) else 'FAILS'}; PREDICTION 2 {'HOLDS' if all(v[1] for v in verdict) else 'FAILS'}")
    # agreement of the scans' own readings
    r = lambda a, b: np.array([np.corrcoef(a[:, j], b[:, j])[0, 1] for j in range(a.shape[1])])
    sp = [B.line(pat[t][0], own["train"][:, [i]], pat[t][1]) for t in ("T1", "FLAIR")]
    lines.append(f"readings from the scans, new people: spot R2 T1 {B.r2(spot, sp[0])[0]:.3f} FLAIR {B.r2(spot, sp[1])[0]:.3f}, agreement {r(*sp)[0]:.3f}")
    for w_, (a, b, p, q) in ways.items():
        kinds = {"straight line": [B.line(pat[t][0], p, pat[t][1]) for t in ("T1", "FLAIR")]}
        made = []
        for t in ("T1", "FLAIR"):
            new, inside = B.line(pat[t][0], a, pat[t][1], True)
            made.append(B.targets(inside, new)[3])
        kinds["bends of the loud things' readings"] = made
        for k, (x, y) in kinds.items():
            lines.append(f"  {w_}, {k}: bends' agreement mean {r(x, y).mean():.3f}, median {np.median(r(x, y)):.3f}, above the spot's in {np.mean(r(x, y) > r(*sp)[0]):.0%}; R2 T1 {B.r2(q, x).mean():.3f} FLAIR {B.r2(q, y).mean():.3f}")
    (S / "sim.json").write_text(json.dumps(js, indent=1))
    (S / "sim.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nBENDS B DONE", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))

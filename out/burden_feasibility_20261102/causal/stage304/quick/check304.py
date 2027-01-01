"""Gate 4 of stage 304's bias test, made-up data only: the job's own functions (bias304.estimate and its words) must repeat the sizing table
of the notes, and R3 must fire in at most 2 of 40 data sets with no gap and in at least 32 of 40 with the expected gap.
  python check304.py table PROCS OUT.json [first last]     # sizing_real.py's 21 data sets, 84 measures, 30 studies each as there
  python check304.py r3 PROCS OUT.json gap|none [first last]
  python check304.py say OUT.json ..."""
import json, sys, time
import numpy as np
import sizing_real as Y  # its imports load the stand-ins for torch, which the reader never uses
import bias304 as F
import both304 as B
import core281 as C
from concurrent.futures import ProcessPoolExecutor
N, TR = 982, 710
HELD = np.arange(N) >= TR
READS = {"R": (.464, .630), "A": (.259, .503)}  # quick check Q's one-scan reads of lesion load, T1 and FLAIR


def table_world(seed, loud):
    """sizing_real.one's data set, drawn the same way."""
    r = np.random.default_rng([seed, 3041, int(loud * 100)]); f, X = r.standard_normal((N, Y.F)), []; common = r.standard_normal(f.shape)
    w = np.r_[np.full(Y.F // 2, loud), np.ones(Y.F // 2)]
    for _ in range(2):
        H = w * (np.sqrt(.95) * f + np.sqrt(.05) * (np.sqrt(.5) * common + np.sqrt(.5) * r.standard_normal(f.shape)))
        X.append(np.tanh(H @ (r.standard_normal((Y.F, 512)) / np.sqrt(Y.F)) + .3 * r.standard_normal(512)) + .25 * r.standard_normal((N, 512)))
    a = r.standard_normal((Y.F // 2, Y.G)); a /= np.linalg.norm(a, axis=0); lift = np.minimum(Y.READ / Y.FULL[loud], 1)
    return np.sqrt(lift) * (f[:, :Y.F // 2] @ a) + np.sqrt(1 - lift) * r.standard_normal((N, Y.G)), np.hstack(X)


def table_one(job):
    from threadpoolctl import threadpool_limits
    seed, loud = job
    with threadpool_limits(limits=1):
        M, X = table_world(seed, loud); e = F.estimate({"c": X}, M, [f"{n}_{seed}" for n in Y.NAMES], HELD, C.BOOT_SEED_FS, 30)
    b, u, p = e["bias"]["c"][None], e["unread"]["c"][None], e["price"]; out = {"seed": seed, "loud": loud, "price": float(p[0].mean())}
    for x, j in (("les", Y.LES), ("ven", Y.VEN)):
        s = F.side({"bias": b, "unread": u, "price": p}, j); out[x] = {k: s[k] for k in ("bias", "unread", "over")}
    out["r1"] = F.word_r1(*out["les"]["bias"][1:])
    for k, bb in (("as it is", b), ("square root", b * np.sqrt(1 / np.clip(u, .02, None))), ("square", b * u), ("same for all", np.broadcast_to(b.mean(2, keepdims=True), b.shape))):
        m = F.point(F.average_miss(bb, p, u)); out[k] = [*m, F.word_r2(*m[1:])]
    return out


def r3_world(seed, gap):
    """Three seeds of each model, two scans each. What a scan shows of the lesions is the lesions plus an error that a model's seeds mostly
    share (.8). 'gap': the reads quick check Q found. 'none': both models read alike, each with errors of its own."""
    r = np.random.default_rng([seed, 3043, int(gap)]); Z = r.standard_normal((N, 24)); L = r.standard_normal(N); out = {}
    for c in ("R", "A"):
        want = READS[c] if gap else np.mean([READS["R"], READS["A"]], 0); own = r.standard_normal((2, N))
        for s in range(3):
            for v in range(2):
                q = min(want[v] / .92, .99); e = np.sqrt(.8) * own[v] + np.sqrt(.2) * r.standard_normal(N)
                H = np.c_[np.sqrt(q) * L + np.sqrt(1 - q) * e, np.sqrt(.8) * Z + np.sqrt(.2) * r.standard_normal(Z.shape)]
                out[c, s, v] = np.tanh(H @ (r.standard_normal((25, 512)) / 5) + .3 * r.standard_normal(512)) + .25 * r.standard_normal((N, 512))
    return L[:, None], out


def r3_one(job):
    from threadpoolctl import threadpool_limits
    seed, gap = job
    with threadpool_limits(limits=1):
        L, codes = r3_world(seed, gap); e = F.estimate(codes, L, [f"r3_{seed}"], HELD, C.BOOT_SEED_FS)
    b = {(c, v): np.array([e["bias"][c, s, v][:, 0] for s in range(3)]) for c in "RA" for v in (0, 1)}
    one = {c: F.one_scan(b[c, 0], b[c, 1]) for c in "RA"}; d, pairs = F.compare(one["A"], one["R"])
    return {"seed": seed, "gap": gap, "reads": {f"{c}{v}": float(np.median([1 - e["unread"][c, s, v][0, 0] for s in range(3)])) for c in "RA" for v in (0, 1)},
            "bias": {c: float(np.median(one[c][:, 0])) for c in "RA"}, "price": float(e["price"][0, 0]), "d": d, "pairs": [min(pairs), max(pairs)], "word": F.word_r3(*d, pairs)}


def say(files):
    R = [x for f in files for x in json.load(open(f))]; T, Q = [x for x in R if "loud" in x], [x for x in R if "gap" in x]
    for loud in sorted({x["loud"] for x in T}, reverse=True):
        t = [x for x in T if x["loud"] == loud]; g = lambda k, i: np.array([x[k][i] for x in t]); h = lambda x, k: np.array([v[x][k] for v in t])
        print(f"strength {loud}: {len(t)} data sets; price {np.mean([x['price'] for x in t]):.3f}")
        print(f"  R1: clear {sum(x['r1'].startswith('clear') for x in t)}; bias {h('les', 'bias')[:, 0].mean():.3f}, interval +-{(h('les', 'bias')[:, 2] - h('les', 'bias')[:, 1]).mean() / 2:.3f}; unread {h('les', 'unread')[:, 0].mean():.2f}; minus the rule {h('les', 'over')[:, 0].mean():+.3f}")
        print(f"  ventricle: bias {h('ven', 'bias')[:, 0].mean():.3f}, unread {h('ven', 'unread')[:, 0].mean():.2f}, minus the rule {h('ven', 'over')[:, 0].mean():+.3f}")
        for k in ("as it is", *(("square root", "square", "same for all") if loud == 1 else ())):
            print(f"  R2, {k}: average miss {g(k, 0).astype(float).mean():.3f}, interval {g(k, 1).astype(float).mean():.3f} to {g(k, 2).astype(float).mean():.3f}; "
                  + ", ".join(f"{w} {sum(x[k][3] == w for x in t)}" for w in ("the rule gives the size", "unclear", "it does not")))
    for gap in sorted({x["gap"] for x in Q}, reverse=True):
        t = [x for x in Q if x["gap"] == gap]
        print(f"R3, {'expected gap' if gap else 'no gap'}: {len(t)} data sets; reads " + ", ".join(f"{k} {np.mean([x['reads'][k] for x in t]):.3f}" for k in ("R0", "R1", "A0", "A1"))
              + f"; bias contrastive {np.mean([x['bias']['R'] for x in t]):.3f}, autoencoder {np.mean([x['bias']['A'] for x in t]):.3f}; D {np.mean([x['d'][0] for x in t]):+.3f} (sd {np.std([x['d'][0] for x in t]):.3f}), interval +-{np.mean([(x['d'][2] - x['d'][1]) / 2 for x in t]):.3f}")
        for w in ("the autoencoder costs more", "the contrastive code costs more", "no clear difference"):
            print(f"    {w}: {sum(x['word'] == w for x in t)}")


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "say":
        say(sys.argv[2:]); sys.exit()
    t, procs, out, rest = time.time(), int(sys.argv[2]), sys.argv[3], sys.argv[4:]
    if what == "table":
        a, b = (int(x) for x in rest) if rest else (0, 7); f, jobs = table_one, [(s, l) for s in range(a, b) for l in Y.FULL]
    else:
        a, b = (int(x) for x in rest[1:]) if len(rest) > 1 else (0, 40); f, jobs = r3_one, [(s, rest[0] == "gap") for s in range(a, b)]
    with ProcessPoolExecutor(procs) as p:
        R = list(p.map(f, jobs, chunksize=1))
    json.dump(R, open(out, "w")); print(what, rest, len(R), "data sets,", round(time.time() - t), "s")

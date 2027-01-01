"""bends/RULES.md, part E.   python thrown_bends.py OUT A JOBS      Group numbers only; saved networks and codes only."""
import json
import sys
from pathlib import Path

import bend418 as B
import numpy as np

SEEDS, K = (42, 1, 2), 100
ORDER = ("usual contrastive, step 2,000", "usual contrastive", "autoencoder", "contrastive + task", "autoencoder + task", "tuned autoencoder")
TUNED = ORDER[-1]


def halves(x, y, times=20):
    """Fitted on one half of these people, scored on the other, both ways: (times, people, columns) of predictions."""
    out = np.empty((times, *y.shape))
    for k in range(times):
        w = np.random.default_rng([418, k]).permutation(len(x))
        for i, j in ((w[:len(x) // 2], w[len(x) // 2:]), (w[len(x) // 2:], w[:len(x) // 2])):
            out[k][j] = B.line(x[i], y[i], x[j])
    return out


def one(x, y, w=None):
    """People x numbers, people x patterns -> R2 by halves of the 431, by the 1,121, and the first for every draw of people."""
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        x, t = x.astype(np.float64), y[1121:]
        p = halves(x[1121:], t)
        return np.mean([B.r2(t, q) for q in p], 0), B.r2(t, B.line(x[:1121], y[:1121], x[1121:])), None if w is None else np.mean([B.r2(t, q, w) for q in p], 0)


def partial(a, b, c):
    from scipy.stats import rankdata
    a, b, c = (rankdata(x) - (len(x) + 1) / 2 for x in (a, b, c))
    return float(np.corrcoef(a - c * (a @ c) / (c @ c), b - c * (b @ c) / (c @ c))[0, 1])


def main(out, A, jobs):
    import adni_bends as P
    import look418
    import read384 as Q
    import score418u as U
    import torch
    from joblib import Parallel, delayed
    from scipy.stats import spearmanr

    A, out = Path(A), Path(out)
    look418.N_FIT = 1121
    ids = tuple(np.load(A / "stage384/ids.npy").astype(str)[a:b] for a, b in ((0, 1121), (1121, 1396), (1396, 1552)))
    code, nets, scores, loud = {}, {}, [], []
    for name in ORDER[1:-1]:
        stage, tag, loss, step = P.KIND[name]
        for s in SEEDS:
            code[name, s] = Q.code_file(A / stage / "exports" / (P.HEAD.format(tag, loss, s) + f"_step{step:05d}.npz"), ids)[0]
    for s in SEEDS:
        code[TUNED, s] = Q.code_file(A / f"stage353/exports/final_s{s}_40000.npz", ids)[0]
        for step in (2000, 20000):
            state = torch.load(A / "runs" / P.HEAD.format("", "aeenc", s) / f"model_{step:05d}.pt", map_location="cpu")
            assert state["step"] == step
            nets[step, s] = [U.network({k.removeprefix(q): t for k, t in state["model"].items() if k.startswith(q)}) for q in ("encoder.net.", "encoder_v1.net.")]
    made = {n: np.empty((2, 1552, 512), np.float32) for n in nets}
    for v, view in enumerate(("t1", "flair")):
        scans = np.concatenate([np.load(A / f"bank_n4_96/{s}_{view}.npy", mmap_mode="r") for s in ("train", "val", "test")]).astype(np.float32)
        with torch.no_grad():
            for i in range(0, 1552, 32):
                x = torch.from_numpy(scans[i:i + 32])[:, None]
                for n, pair in nets.items():
                    made[n][v, i:i + 32] = pair[v](x).numpy()
        (_, x), = look418.flat([scans])
        del scans
        x -= x[:1121].mean(0, dtype=np.float64).astype(np.float32)
        t, g = torch.from_numpy(x), torch.zeros(1552, 1121, dtype=torch.float64)
        for i in range(0, x.shape[1], 32768):
            z = t[:, i:i + 32768]
            g += (z @ z[:1121].T).double()
        g = g.numpy()
        lam, u = np.linalg.eigh(g[:1121])
        lam, u = lam[::-1][:300], u[:, ::-1][:, :300]
        scores.append(g @ (u / np.sqrt(lam)))
        loud.append(np.log(lam[:K] / 1121))
        del x, t
        print(view, "read", flush=True)
    for s in SEEDS:
        a, b = made[20000, s], code["usual contrastive", s]
        if (np.abs(a - b) / np.maximum(b.std(1, keepdims=True), 1e-12)).max() > 1e-2:
            raise SystemExit("A CHECK FAILS: other codes than the saved ones")
        code[ORDER[0], s] = made[2000, s]
    y = [x[:, :K] / x[:1121, :K].std(0) for x in scores]
    said = [B.line(scores[1 - v][:1121], y[v][:1121], scores[1 - v][1121:]) for v in range(2)]
    shared = [B.r2(y[v][1121:], said[v]) for v in range(2)]
    w = np.stack([np.bincount(np.random.default_rng([418, 431, i]).integers(431, size=431), minlength=431) for i in range(2000)]).astype(float)
    if not all(np.isfinite(x).all() for x in [*code.values(), *scores, *shared]):
        raise SystemExit("A CHECK FAILS: not finite")
    mix = np.random.default_rng(0).permutation(1552)
    keys = [(n, s, v) for n, s in code for v in range(2)] + [("shuffled", 42, v) for v in range(2)]
    held = dict(zip(keys, Parallel(n_jobs=jobs)(delayed(one)(code["usual contrastive" if n == "shuffled" else n, s][v][mix if n == "shuffled" else slice(None)], y[v], w if n in ("usual contrastive", "autoencoder", TUNED) else None) for n, s, v in keys)))
    if max(held["shuffled", 42, v][h].mean() for v in range(2) for h in range(2)) > .02:
        raise SystemExit("A CHECK FAILS: shuffled people")
    lines, js, sign, ok = [], {}, {}, {}
    ten = np.concatenate([s[:10] for s in shared])
    lines.append("shared (R2 from the other scan), 100 patterns: T1 middle {:.3f}, FLAIR {:.3f}; ten loudest of each scan: mean {:.3f}, range {:.3f} to {:.3f} (T1 {:.3f}, FLAIR {:.3f}); rank correlation of shared with loud T1 {:.2f}, FLAIR {:.2f}".format(
        *(np.median(s) for s in shared), ten.mean(), ten.min(), ten.max(), *(s[:10].mean() for s in shared), *(spearmanr(shared[v], loud[v])[0] for v in range(2))))
    more, louder = [s >= np.median(s) for s in shared], [np.arange(K) < K // 2] * 2
    mean = lambda f: float(np.mean([f(v) for v in range(2)]))
    for h, word in ((0, "MAIN (halves of the 431)"), (1, "BESIDE IT (fitted on the 1,121)")):
        lines.append(word)
        r = lambda n, s, v: held[n, s, v][h]
        with_shared = {(n, s): mean(lambda v: partial(r(n, s, v), shared[v], loud[v])) for n, s in code}
        with_loud = {(n, s): mean(lambda v: partial(r(n, s, v), loud[v], shared[v])) for n, s in code}
        for n in ORDER:
            box = [np.mean([r(n, s, v)[(louder[v] == a) & (more[v] == b)].mean() for s in SEEDS for v in range(2)]) for a, b in ((True, True), (True, False), (False, True), (False, False))]
            js[f"{word} | {n}"] = {"with shared": [with_shared[n, s] for s in SEEDS], "with loud": [with_loud[n, s] for s in SEEDS], "groups": [float(x) for x in box]}
            lines.append(f"  {n}: held with shared (loudness out) {np.mean([with_shared[n, s] for s in SEEDS]):+.3f} (" + ", ".join(f"{with_shared[n, s]:+.3f}" for s in SEEDS) + f"); with loud (sharedness out) {np.mean([with_loud[n, s] for s in SEEDS]):+.3f} (" + ", ".join(f"{with_loud[n, s]:+.3f}" for s in SEEDS) + f"); mean held: louder+more shared {box[0]:.3f}, louder+less {box[1]:.3f}, quieter+more {box[2]:.3f}, quieter+less {box[3]:.3f}")
        c, a, first = "usual contrastive", "autoencoder", ORDER[0]
        level, gap = np.mean([with_shared[c, s] for s in SEEDS]), [with_shared[c, s] - with_shared[a, s] for s in SEEDS]
        lost = {s: [r(first, s, v) - r(c, s, v) for v in range(2)] for s in SEEDS}
        parts = {s: (mean(lambda v: lost[s][v][~more[v]].mean()), mean(lambda v: lost[s][v][more[v]].mean())) for s in SEEDS}
        share = {s: tuple(mean(lambda v, w=w: lost[s][v][more[v] == w].mean() / r(first, s, v)[more[v] == w].mean()) for w in (False, True)) for s in SEEDS}
        extra = [share[s][0] - share[s][1] for s in SEEDS]
        by_loud = [with_loud[a, s] - with_loud[c, s] for s in SEEDS]
        e = ok[h] = level >= .30 and min(gap) > 0, min(extra) > 0, min(by_loud) > 0
        sign[h] = [np.sign(x) for x in (level, np.mean(gap), np.mean(extra), np.mean(by_loud))]
        lines += [f"  (e1) {'HOLDS' if e[0] else 'FAILS'}: contrastive {level:+.3f} (.30 needed); minus autoencoder " + ", ".join(f"{x:+.3f}" for x in gap),
                  f"  (e2) {'HOLDS' if e[1] else 'FAILS'}: SHARE lost from step 2,000 to 20,000, less shared / more shared half " + ", ".join(f"{p:+.3f}/{q:+.3f}" for p, q in share.values()) + "; plain loss " + ", ".join(f"{p:+.3f}/{q:+.3f}" for p, q in parts.values()) + "; loss with shared, loudness out " + ", ".join(f"{mean(lambda v, s=s: partial(lost[s][v], shared[v], loud[v])):+.3f}" for s in SEEDS),
                  f"  (e3) {'HOLDS' if e[2] else 'FAILS'}: autoencoder minus contrastive " + ", ".join(f"{x:+.3f}" for x in by_loud)]
    drawn = [B.r2(y[v][1121:], said[v], w) for v in range(2)]
    unit = lambda x: (x - x.mean()) / x.std()
    line = lambda lead, sh, v: np.linalg.lstsq(np.c_[np.ones(K), unit(sh), unit(loud[v])], lead, rcond=None)[0][1:]
    for other in ("autoencoder", TUNED):
        c, mark = "usual contrastive", "" if other != TUNED else "(e6, beside) "
        lead = [np.mean([held[c, s, v][0] - held[other, s, v][0] for s in SEEDS], 0) for v in range(2)]
        lead_w = [np.mean([held[c, s, v][2] - held[other, s, v][2] for s in SEEDS], 0) for v in range(2)]
        b = np.mean([line(lead[v], shared[v], v) for v in range(2)], 0)
        ends = np.percentile([np.mean([line(lead_w[v][i], drawn[v][i], v) for v in range(2)], 0) for i in range(len(w))], [2.5, 97.5], 0)
        lines.append(f"{mark}(e4) contrastive minus {other}: {'HOLDS' if ends[0][0] > 0 and ends[1][1] < 0 else 'FAILS'}: per spread of shared {b[0]:+.3f} [{ends[0][0]:+.3f}, {ends[1][0]:+.3f}], per spread of loud {b[1]:+.3f} [{ends[0][1]:+.3f}, {ends[1][1]:+.3f}]; mean lead {np.mean(lead):+.3f}")
        boxes = {}
        for m, a in ((True, True), (True, False), (False, True), (False, False)):
            on = []
            for v in range(2):
                half = np.flatnonzero(more[v] == m)
                on.append(half[:len(half) // 2] if a else half[len(half) // 2:])      # patterns stand in order of loudness
            per = lambda n: [np.mean([held[n, s, v][0][on[v]].mean() for v in range(2)]) for s in SEEDS]
            draws = np.percentile(np.mean([lead_w[v][:, on[v]].mean(1) for v in range(2)], 0), [2.5, 97.5])
            boxes[m, a] = np.subtract(per(c), per(other))
            lines.append(f"  {mark}(e5) {'more' if m else 'less'} shared, {'louder' if a else 'fainter'}: contrastive {np.mean(per(c)):.3f}, {other} {np.mean(per(other)):.3f}, lead {boxes[m, a].mean():+.3f} [{draws[0]:+.3f}, {draws[1]:+.3f}], pairs " + ", ".join(f"{x:+.3f}" for x in boxes[m, a]))
        lines.append(f"{mark}(e5) {'HOLDS' if min(boxes[True, False]) > 0 and max(boxes[False, True]) < 0 else 'FAILS'}")
        if other == TUNED:
            q = lambda s: [np.mean([partial(held[n, s, v][0], shared[v], loud[v]) for v in range(2)]) for n in (c, other)]
            l = lambda s: [np.mean([partial(held[n, s, v][0], loud[v], shared[v]) for v in range(2)]) for n in (c, other)]
            lines.append("(e6, beside) with shared, contrastive minus tuned: " + ", ".join(f"{q(s)[0] - q(s)[1]:+.3f}" for s in SEEDS) + "; with loud, tuned minus contrastive: " + ", ".join(f"{l(s)[1] - l(s)[0]:+.3f}" for s in SEEDS))
    one_, two = ok[0][0] and ok[0][1], all(ok[0])
    clash = sign[0][:3] != sign[1][:3]
    lines.append("VERDICT 1: " + ("CAN'T TELL (the check has another sign)" if clash else "on ADNI the match throws out what the two scans don't share" if one_ else "not said"))
    lines.append("VERDICT 2: " + ("CAN'T TELL (the check has another sign)" if sign[0] != sign[1] else "the autoencoder keeps by loudness" if two else "not said"))
    (out / "thrown3.json").write_text(json.dumps(js, indent=1))
    (out / "thrown3.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nBENDS E DONE", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]))

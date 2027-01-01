"""Rules 13, 14 and 18: the stronger autoencoders over ALL good steps, before and after the jump (path34r_*.txt says which piece holds which step).   py26.sh strong34r.py codes|read [512 128]"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import score34 as Q

WIDTHS = [int(w) for w in sys.argv[2:]] or [512, 128]
PLAIN = {512: .0061, 128: .0092}


def path(w):
    """[(step, error, piece, the piece's own step)], good steps only"""
    out, start, last = [], 0, "first"
    for k in (Q.S / f"path34r_{w}.txt").read_text().splitlines():
        s, e, p = k.split()
        if p != last:
            start, last = out[-1][0], p
        out.append((int(s), float(e), p, int(s) - start))
    return out


file = lambda w, p: Q.S / (f"codes/r34_strong{w}_1e3still_6_course.npz" if p == "first" else f"codes/r34_strong{w}_{p.split('413')[1].split('_')[0]}_6_course.npz")


def codes():
    import score398 as P

    for w in WIDTHS:
        for p in dict.fromkeys(k[2] for k in path(w)):
            if p != "first":
                P.course(Q.D / "runs" / p, file(w, p), [k[3] for k in path(w) if k[2] == p]), print("codes of", w, p[-60:], flush=True)


def read():
    names, own = Q.W.truth()
    i, keep, lines = names.index("spot"), Q.S / "cache34r.npz", []
    rest = [j for j in range(8) if j != i]
    cache, base = dict(np.load(keep)) if keep.exists() else {}, dict(np.load(Q.S / "cache34.npz"))
    old = dict(np.load(Q.S / "cache34s.npz"))
    for w in WIDTHS:
        steps = path(w)
        jobs = {}
        for s, _, p, own_step in steps:
            with np.load(file(w, p)) as h:
                for v, t in enumerate(Q.SCANS):
                    jobs[f"{w}|{s}|{t}"] = h[f"test_{own_step}"][v], own
        todo = {k: v for k, v in jobs.items() if f"{k}|r2" not in cache}
        if not all(np.isfinite(x).all() for x, _ in todo.values()):
            raise SystemExit("A CHECK FAILS: not finite")
        with ProcessPoolExecutor(4) as pool:
            for k, (a, y, p) in zip(todo, pool.map(Q.told, todo.values())):
                cache |= {f"{k}|r2": a, f"{k}|y": y[:, i], f"{k}|p": p[:, i]}
        np.savez(keep, **cache)
        spot = {s: [float(cache[f"{w}|{s}|{t}|r2"][i]) for t in Q.SCANS] for s, *_ in steps}
        far = max(abs(spot[s][v] - float(old[f"{w}|1e3still|{s}|{t}|r2"][0])) for s, _, p, _ in steps if p == "first" for v, t in enumerate(Q.SCANS))
        if far > 1e-6:
            raise SystemExit(f"A CHECK FAILS: the first piece's readings come back within {far}")
        best, end = max(spot, key=lambda q: min(spot[q])), steps[-1][0]
        seven = lambda get: float(np.mean([get(t, "r2")[rest].mean() for t in Q.SCANS]))
        lines += [f"stronger autoencoder {w}, seed 6, spot by good step (T1/FLAIR; error on others): " + "; ".join(f"{s // 1000}k {spot[s][0]:.2f}/{spot[s][1]:.2f} {e:.4f}" for s, e, *_ in steps),
                  f"    at the end ({end:,}): " + "; ".join(f"{t}: " + " ".join(f"{n} {x:.2f}" for n, x in zip(names, cache[f'{w}|{end}|{t}|r2'])) for t in Q.SCANS),
                  f"    error {steps[-1][1]:.4f}, plain patterns {PLAIN[w]:.4f}: " + ("NOT TRAINED OUT" if steps[-1][1] > PLAIN[w] else "below the plain patterns")]
        for c in Q.SEEDS:
            con = lambda t, what: base[f"contrastive {w}|{c}|20000|{t}|{what}"]
            for word, s in (("best step", best), ("last step", end)):
                auto = lambda t, what: cache[f"{w}|{s}|{t}|{what}"]
                cloud = lambda get: np.min([Q.drawn(get(t, "y"), get(t, "p")) for t in Q.SCANS], 0)
                gap = min(con(t, "r2")[i] for t in Q.SCANS) - min(spot[s])
                low, high = np.percentile(cloud(con) - cloud(auto), (2.5, 97.5))
                each = "; ".join(f"{t} {con(t, 'r2')[i] - auto(t, 'r2')[i]:+.3f} [{np.percentile(Q.drawn(con(t, 'y'), con(t, 'p')) - Q.drawn(auto(t, 'y'), auto(t, 'p')), 2.5):+.3f}, {np.percentile(Q.drawn(con(t, 'y'), con(t, 'p')) - Q.drawn(auto(t, 'y'), auto(t, 'p')), 97.5):+.3f}]" for t in Q.SCANS)
                lines.append(f"    contrastive {w} seed {c} against its {word} {s:,}: weaker scan {gap:+.3f} [{low:+.3f}, {high:+.3f}] {'LEADS' if gap >= .15 and low > 0 else 'NO LEAD SHOWN'}; {each}; seven others {seven(con):.3f} against {seven(auto):.3f}")
    (Q.S / "strong34r.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nSTRONG DONE", flush=True)


if __name__ == "__main__":
    {"codes": codes, "read": read}[sys.argv[1]]()

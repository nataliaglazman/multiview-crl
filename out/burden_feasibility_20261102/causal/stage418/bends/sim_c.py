"""bends/RULES.md, part C3.   OMP_NUM_THREADS=1 py26.sh sim_c.py JOBS"""
import sys

import numpy as np
import sim_bends as M

B, D = M.B, M.D


def curved(x, ys):
    """read326's reader (one block): predictions, five folds within the new people."""
    import read326
    import wide413
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        x = wide413.guarded(x)
        return predictions(read326, x, ys, [x.shape[1]])


def predictions(read326, x, ys, widths):
    """read326.read's last line gives R2 only: the same function with its predictions handed out."""
    import inspect
    src = inspect.getsource(read326.read)
    old = "return 1 - ((y - predicted) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)"
    assert src.count(old) == 1
    space = dict(vars(read326))
    exec(src.replace(old, "return predicted, y"), space)
    return space["read"](x, ys, widths)


def main(jobs):
    import causal_bundle
    import wide413
    from joblib import Parallel, delayed

    names, _ = wide413.truth()
    with np.load(wide413.OLD.format(6), allow_pickle=True) as b:
        whole, own_te = b["z_content"].astype(float), b["z_own"].astype(float)
    bank = D / "bank_causal_nofield_fixedpos_s302a"
    z = np.load(bank / "train_zc.npy").astype(np.float64)
    own = np.insert(np.asarray(causal_bundle.own_noise(z, str(bank), [0, 1, 2, 5, 6, 7, 8]), float), 3, z[:, 3], 1)
    both = lambda q: np.c_[q[:, :3], .6 * q[:, 0] + .8 * q[:, 3], q[:, 5:9]]      # stage 302's factors: the spot's value holds brain
    gap = np.abs(both(np.load(bank / "test_zc.npy").astype(np.float64)) - whole).max()
    if gap > 1e-5:
        raise SystemExit(f"A CHECK FAILS: other factors, {gap}")
    y, new = np.c_[both(z), own], np.c_[whole, own_te]
    lines = []
    for word, tag in (("turned up", "_quiet398"), ("as drawn (described)", "")):
        pat = M.loudest(str(bank) + tag)
        p = [B.line(pat[t][0], y, pat[t][1]) for t in ("T1", "FLAIR")]
        got = Parallel(n_jobs=jobs)(delayed(curved)(pat[t][1], new) for t in ("T1", "FLAIR"))
        q = [g[0] for g in got]
        r2 = lambda e: np.array([B.r2(new, x) for x in e])
        a, b = r2(p), 1 - np.array([((g[1] - g[0]) ** 2).sum(0) / ((g[1] - g[1].mean(0)) ** 2).sum(0) for g in got])
        cor = lambda e: np.array([np.corrcoef(e[0][:, j], e[1][:, j])[0, 1] for j in range(16)])
        best = a.mean(0) >= b.mean(0)
        r, s = np.where(best, cor(p), cor(q)), np.where(best, a, b)
        lines.append(f"{word}: factor: agreement (R2 T1, FLAIR; reader)")
        for k, kind in ((0, "as it is"), (8, "own part")):
            lines += [f"  {names[j]}, {kind}: {r[j + k]:.3f} ({s[0, j + k]:.2f}, {s[1, j + k]:.2f}; {'line' if best[j + k] else 'curved'})" for j in range(8)]
        top, spot = r.max(), r[8 + names.index("spot")]
        lines.append(f"  highest {top:.3f}, its square {top**2:.3f}; the spot's own part {spot:.3f}; below the square: {(r[:8] < top**2).sum()} of 8 factors, {(r[8:] < top**2).sum()} of 8 own parts" + (f": PREDICTION {'HOLDS' if spot < top**2 else 'FAILS'}" if tag else ""))
    (M.S / "sim_c.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nBENDS C3 DONE", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))

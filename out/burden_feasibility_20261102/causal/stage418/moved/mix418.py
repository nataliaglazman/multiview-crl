"""RULES_M5.md.   python mix418.py OUT A"""
import json
import sys
from pathlib import Path

import numpy as np


def mixtures(u, v):
    """Two sets of (weights for u, weights for v), 10 columns each."""
    def loud(x, k):
        m = x.mean(0)
        _, s, vt = np.linalg.svd(x - m, full_matrices=False)
        return vt[:k].T / s[:k]      # scores have length 1
    a, b = loud(u, 20), loud(v, 20)
    l, _, r = np.linalg.svd(((u - u.mean(0)) @ a).T @ ((v - v.mean(0)) @ b))
    p = loud((u + v) / 2, 10)
    return {"canonical": (a @ l[:, :10], b @ r.T[:, :10]), "principal": (p, p)}


def one(c, u, v):
    import price418 as M
    import slopes418 as Z

    g1, g2, n, got = Z.beyond(u, c[0]), Z.beyond(v, c[1]), len(u), []
    z = lambda x: (x - x.mean(0)) / x.std(0)
    for split in range(10):
        rng = np.random.default_rng([418, 5, split])
        order, mix = rng.permutation(n), rng.permutation(n)
        for swap in (0, 1):
            fit, new = (order[:n // 2], order[n // 2:])[::1 - 2 * swap]
            here = [x[new] - x[new].mean(0) for x in c]
            idx = M.batches(*here, True)
            for line, w in (("real", g2), ("shuffled", g2[mix])):
                for kind, (a, b) in mixtures(g1[fit], w[fit]).items():
                    p, q = z(g1[new] @ a), z(w[new] @ b)
                    s = np.array([Z.slopes(*here, p[:, j], q[:, j], idx) for j in range(10)])
                    got.append((split, line, kind, float((p * q).mean(0).max()), float((s[:, 0] - s[:, 1]).max()), int((s[:, 0] > s[:, 1]).sum()), *[float(x) for x in s[np.argmax(s[:, 0] - s[:, 1])]], (p * q).mean(0).tolist(), (s[:, 0] - s[:, 1]).tolist()))
    return got


def main(out, A):
    import price418 as M
    import read384 as Q
    import read420 as R
    from joblib import Parallel, delayed

    A = Path(A)
    p = Q.people_of(A / "stage418u", "all")
    y = R.scaled(p)
    with np.load(A / "stage418k/local/gram_scaneqN.npz") as d:
        u, v = (R.predicted(p, d[f"all_{i}"], d[f"all_{i}_columns"], y)[p.held][:, :253] for i in range(2))
    held, codes = p.rows[p.held], {}
    head = "adni_n4_96_codebatch_predict0_{}c512_20k_j1p5_aeenc_scanonly_s{}_step20000.npz"
    for k, folder, t in (("usual", "stage333", ""), ("L2", "stage418p", "aimlocal418_small256w0_")):
        for s in (42, 1, 2):
            x, _ = Q.code_file(A / folder / "exports" / head.format(t, s))
            codes[f"{k} {s}"] = [M.standard(x[i][:1121], x[i][held]) for i in range(2)]
    js, lines = {}, []
    for k, got in zip(codes, Parallel(n_jobs=6)(delayed(one)(c, u, v) for c in codes.values())):
        for kind in ("canonical", "principal"):
            for line in ("real", "shuffled"):
                rows = [g for g in got if g[1] == line and g[2] == kind]
                per = np.array([np.mean([g[3:8] for g in rows if g[0] == s], 0) for s in range(10)])
                q = js[f"{k} {kind} {line}"] = {"mean": per.mean(0).tolist(), "spread over splits": per.std(0, ddof=1).tolist(), "by mixture, agreement": np.mean([g[8] for g in rows], 0).tolist(), "by mixture, pull minus room": np.mean([g[9] for g in rows], 0).tolist(),
                                                "by mixture, share of halves with pull above room": (np.array([g[9] for g in rows]) > 0).mean(0).tolist()}
                m, sd = per.mean(0), per.std(0, ddof=1)
                lines.append(f"{k}, {kind}, {line}: largest agreement {m[0]:.2f} ({sd[0]:.2f}); largest pull minus room {m[1]:+.3f} ({sd[1]:.3f}), there pull {m[3]:.3f} room {m[4]:.3f}; pull above room {m[2]:.1f} of 10 ({sd[2]:.1f}); first five: agreement " + " ".join(f"{x:.2f}" for x in q["by mixture, agreement"][:5]) + ", pull minus room " + " ".join(f"{x:+.2f}" for x in q["by mixture, pull minus room"][:5]))
    Path(out).with_suffix(".json").write_text(json.dumps(js, indent=1))
    Path(out).with_suffix(".txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nMIX DONE", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])

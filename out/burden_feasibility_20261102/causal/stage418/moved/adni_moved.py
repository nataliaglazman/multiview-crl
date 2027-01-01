"""RULES.md M3, M4 on ADNI.   python adni_moved.py OUT A"""
import json
import sys
from pathlib import Path

import numpy as np


def one(c, u, v, f):
    import price418 as M
    import slopes418 as Z

    idx = M.batches(*c, True)
    gone, whole = Z.plain(*c, f, idx)
    g1, g2 = Z.beyond(u, c[0]), Z.beyond(v, c[1])
    return gone, whole, np.array([Z.slopes(*c, g1[:, j], g2[:, j], idx) for j in range(f.shape[1])]), np.array([np.corrcoef(g1[:, j], g2[:, j])[0, 1] for j in range(f.shape[1])])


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
    f, held, codes = y[p.held][:, :253], p.rows[p.held], {}
    head = "adni_n4_96_codebatch_predict0_{}c512_20k_j1p5_aeenc_scanonly_s{}_step20000.npz"
    for k, folder, t in (("usual", "stage333", ""), ("L2", "stage418p", "aimlocal418_small256w0_")):
        for s in (42, 1, 2):
            x, _ = Q.code_file(A / folder / "exports" / head.format(t, s))
            codes[f"{k} {s}"] = [M.standard(x[i][:1121], x[i][held]) for i in range(2)]
    js, lines = {}, []
    for k, (gone, whole, s, r) in zip(codes, Parallel(n_jobs=6)(delayed(one)(c, u, v, f) for c in codes.values())):
        want = s[:, 0] > s[:, 1]
        js[k] = {"loss": whole, "plain, middle": float(np.median(gone)), "plain, middle part of the loss": float(np.median(gone) / whole), "above 1%": int((gone > .01 * whole).sum()), "above 0": int((gone > 0).sum()), "largest part": float(gone.max() / whole),
                 "pull above room": float(want.mean()), "pull, room, middle": np.median(s, 0).tolist(), "middle agreement of what is left": float(np.median(r))}
        q = js[k]
        lines.append(f"{k}: loss {whole:.4f}; without a measure minus as trained: middle {q['plain, middle']:.6f} ({q['plain, middle part of the loss']:.3%} of the loss), above 1% of it {q['above 1%']}, above 0 {q['above 0']} of 253, largest {q['largest part']:.1%}; pull above room for {want.mean():.0%} of measures (middle pull {q['pull, room, middle'][0]:.3f}, room {q['pull, room, middle'][1]:.3f}; middle agreement of what the code doesn't give {q['middle agreement of what is left']:.2f})")
    Path(out).with_suffix(".json").write_text(json.dumps(js, indent=1))
    Path(out).with_suffix(".txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nMOVED ADNI DONE", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])

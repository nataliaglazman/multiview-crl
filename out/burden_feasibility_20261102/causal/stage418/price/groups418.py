"""Rules: RULES_groups.md.   python groups418.py OUT A"""
import json
import sys
from pathlib import Path

import numpy as np


def main(out, A):
    import all371 as X
    import price418 as M
    import read384 as Q
    import read420 as R
    from joblib import Parallel, delayed
    from sklearn.linear_model import LogisticRegression

    A = Path(A)
    U = A / "stage418u"
    p = Q.people_of(U, "all")
    y = R.scaled(p)
    with np.load(A / "stage418k/local/gram_scaneqN.npz") as d:
        u, v = (R.predicted(p, d[f"all_{i}"], d[f"all_{i}_columns"], y)[p.held][:, :253] for i in range(2))
    f, held = y[p.held][:, :253], p.rows[p.held]
    r = np.array([np.corrcoef(u[:, j], v[:, j])[0, 1] for j in range(253)])
    head, codes = "adni_n4_96_codebatch_predict0_{}c512_20k_j1p5_aeenc_scanonly_s{}_step20000.npz", {}
    for k, folder, t in (("usual", "stage333", ""), ("L2", "stage418p", "aimlocal418_small256w0_")):
        for s in (42, 1, 2):
            x, _ = Q.code_file(A / folder / "exports" / head.format(t, s))
            codes[k, s] = [M.standard(x[i][:1121], x[i][held]) for i in range(2)]
    got = dict(zip(codes, Parallel(n_jobs=6)(delayed(M.priced)(*c, u, v, f, True) for c in codes.values())))
    part = {k: np.array([got[k, s][0][:, 1] for s in (42, 1, 2)]) for k in ("usual", "L2")}
    saved = json.loads((A / "stage418price/result.json").read_text())
    far = max(abs(np.median(part[k][i]) - saved[f"{k} {s}"]["middle price, part of the loss"]) for k in part for i, s in enumerate((42, 1, 2)))
    if far > 1e-9 or [int((part["usual"][i] < .001).sum()) for i in range(3)] != [saved[f"usual {s}"]["below"]["0.001"] for s in (42, 1, 2)]:
        raise SystemExit("A CHECK FAILS: other prices than the saved ones")
    r2 = {n: np.mean([1 - np.load(U / f"reads/{k}{s}_side.npy")[0, :253] for s in (42, 1, 2)], 0) for n, k in (("usual", "c"), ("L2", "q"), ("autoencoder", "e"))}
    log = json.loads((A / "stage418where/result.json").read_text())["measures"]
    loud = np.array([log[n]["log loudness"] for n in X.NAMES[:253]])
    lines, js = [f"middle agreement {np.median(r):.3f}; below .54: {(r < .54).sum()} of 253; lowest {r.min():.2f}, highest {r.max():.2f}",
                 "agreement | measures | middle price usual | share at exactly 0 per copy (42, 1, 2) | in all three | middle price L2 | R2 usual, L2, autoencoder | log loudness"], {}
    for a in np.arange(np.floor(r.min() * 10), np.ceil(r.max() * 10)) / 10:
        on = (r >= a - 1e-12) & (r < a + .1 - 1e-12)
        if on.any():
            zero = part["usual"][:, on] <= 0
            q = js[f"{a:.1f}"] = {"measures": int(on.sum()), "price usual": float(np.median(part["usual"].mean(0)[on])), "zero per copy": zero.mean(1).tolist(), "zero in all": float(zero.all(0).mean()), "price L2": float(np.median(part["L2"].mean(0)[on])), "L2 zero per copy": (part["L2"][:, on] <= 0).mean(1).tolist(),
                                    **{f"R2 {n}": float(np.median(x[on])) for n, x in r2.items()}, "log loudness": float(np.median(loud[on]))}
            lines.append(f"{a:.1f} to {a + .1:.1f} | {on.sum()} | {q['price usual']:.3%} | " + ", ".join(f"{x:.0%}" for x in q["zero per copy"]) + f" | {q['zero in all']:.0%} | {q['price L2']:.3%} | " + ", ".join(f"{q[f'R2 {n}']:.2f}" for n in r2) + f" | {q['log loudness']:.1f}")
    order = np.argsort(r)
    for k in part:
        for i, s in enumerate((42, 1, 2)):
            above = part[k][i] > 0
            m = LogisticRegression(C=1e6, max_iter=10000).fit(r[:, None], above) if 0 < above.sum() < 253 else None
            line = float(-m.intercept_[0] / m.coef_[0, 0]) if m else None
            run = np.convolve(above[order], np.ones(31) / 31, "valid")
            first = float(r[order][15 + np.argmax(run >= .5)]) if (run >= .5).any() else None
            js[f"half above 0, {k} {s}"] = {"line": line, "running": first, "above 0": int(above.sum())}
            lines.append(f"{k} {s}: {above.sum()} of 253 have a price above 0; half of them do at an agreement of {line if line is None else round(line, 2)} (line), {first if first is None else round(first, 2)} (running middle)")
    lines.append(f"usual: largest price among measures with agreement below .54: {part['usual'][:, r < .54].max():.3%}; share at exactly 0 there {(part['usual'][:, r < .54] <= 0).mean():.0%}, at or above .54 {(part['usual'][:, r >= .54] <= 0).mean():.0%}")
    Path(out).with_suffix(".json").write_text(json.dumps(js, indent=1))
    Path(out).with_suffix(".txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nGROUPS DONE", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])

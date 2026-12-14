"""Stage 184, described after the synthetic reading (post hoc): does each synthetic code spread its variance over all
its units, or leave weak directions? a counts every direction of the target once, so a code with near-empty
directions that differ by seed loses agreement there while P (variance-weighted) barely moves. Per code and view, the
eigenvalues of the raw covariance and of the correlation matrix (units standardized), as shares of their total; the
number of directions holding 95% and 99%; the participation ratio; the smallest share. Medians over seeds and views.
    python causal/stage184/code_spectra.py [--out code_spectra.txt]
"""

import argparse
from pathlib import Path

import numpy as np

import seed_stability as S


def shares(x, corr):
    x = x - x.mean(0)
    if corr:
        x = x / x.std(0)
    ev = np.sort(np.linalg.eigvalsh(np.cov(x, rowvar=False)))[::-1].clip(min=0)
    return ev / ev.sum()


def describe(ev):
    cum = np.cumsum(ev)
    return {"n95": int(np.searchsorted(cum, 0.95) + 1), "n99": int(np.searchsorted(cum, 0.99) + 1),
            "pr": float(1 / np.sum(ev ** 2)), "min": float(ev[-1]), "last4": float(ev[-4:].sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    lines = ["code spectra (synthetic main bank; medians over seeds and views; shares of the total variance)"]
    for w in S.SYN_WIDTHS:
        codes, *_ = S.load_synthetic(w, S.HERE.parent)
        for corr in (False, True):
            for side in ("C", "A"):
                rows = [describe(shares(c[v], corr)) for k, c in codes.items() if k.startswith(side) for v in (0, 1)]
                med = {key: float(np.median([r[key] for r in rows])) for key in rows[0]}
                lines.append(f"{w:>3} units, {'correlation' if corr else 'raw covariance':<14} "
                             f"{'contrastive' if side == 'C' else 'autoencoder':<11}: 95% in {med['n95']:.0f}, "
                             f"99% in {med['n99']:.0f} directions; participation ratio {med['pr']:.1f}; "
                             f"smallest {med['min']:.4f}; last four {med['last4']:.4f}")
    text = "\n".join(lines) + "\n"
    print(text, end="")
    if a.out:
        a.out.write_text(text)


if __name__ == "__main__":
    main()

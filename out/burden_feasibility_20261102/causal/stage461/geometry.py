"""Agreement between models about which held-out people resemble each other."""
import itertools
import json

import numpy as np

from anatomy import ROOT, SEEDS, save

OUT = ROOT / "simulation"


def pattern(x):
    x = x.astype(float)
    x = (x - x.mean(0)) / x.std(0)
    k = x @ x.T
    np.fill_diagonal(k, 0)
    n = len(k)
    marg = k.sum(0) / (n - 2)
    k -= marg[None, :] + marg[:, None] - marg.sum() / (n - 1)
    np.fill_diagonal(k, 0)
    np.testing.assert_allclose(k.sum(0), 0, atol=1e-8)
    return (k / np.linalg.norm(k)).ravel()


def main():
    rows = []
    runs = json.loads((OUT / "runs.json").read_text())
    for view, name in enumerate(("T1", "FLAIR")):
        d = {}
        for trial in runs:
            model, seed = trial["arm"], trial["seed"]
            a = np.load(OUT / f"{model}_{seed}.npy")[view]
            d[model, seed] = pattern(a)
        shuffled = pattern(a[np.random.default_rng(461).permutation(len(a))])
        assert abs(d[model, seed] @ shuffled) < .05
        np.testing.assert_allclose(d[model, seed] @ d[model, seed], 1)
        pairs = [("C", "A")]
        for loc in ("within", "cross"):
            for r in ("1", "13"):
                ca = [m + loc + r for m in ("C", "A")]
                pairs.append(tuple(ca))
                pairs.extend((arm, "L" + loc) for arm in ca)
        for a, b in pairs:
            for match in (True, False):
                values = [d[a, i] @ d[b, j] for i, j in itertools.product(SEEDS, repeat=2)
                          if (i == j) == match]
                rows.append(dict(scan=name, left=a, right=b, same_start=match,
                                 pairs=len(values), mean=np.mean(values),
                                 low=min(values), high=max(values)))
    save("geometry.csv", rows)


if __name__ == "__main__":
    main()

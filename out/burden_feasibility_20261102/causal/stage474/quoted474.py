"""Stage 474, after the results, described only: the agreement as quoted for the paper (line fitted on the 710 training people) after the step, for the other networks; and the control path (loud) for small + big."""
import json

import numpy as np

import align474 as M


def main():
    import look471 as L

    p, out = L.people(), {}
    train, new = np.flatnonzero(~p.held), np.flatnonzero(p.held)
    for k in ("untrained", "small", "auto", "plain", "cross", "big"):
        for s in M.SEEDS:
            z = [M.scaled(c, train) for c in np.load(M.O / f"local/{k}_{s}.npz")["clean"]]
            steps = [M.Step(z, train, np.intersect1d(new, fit)) for fit, _ in p.folds]
            for q, t in (("trip", .25), ("trip", 1)) + ((("loud", .5), ("loud", 2)) if k == "big" else ()):
                miss = spread = 0.
                for st, (fit, o) in zip(steps, p.folds):
                    b = np.intersect1d(new, o)
                    x, y = (M.scaled(i, train) for i in st.change(q, t))
                    g = M.guess(x, y, train, b)
                    miss, spread = miss + ((y[b] - g) ** 2).sum(), spread + ((y[b] - y[new].mean(0)) ** 2).sum()
                out.setdefault(f"{k}|{q}|{t}", []).append(float(1 - miss / spread))
        print(k, {i: np.round(v, 3).tolist() for i, v in out.items() if i.startswith(k + "|")}, flush=True)
    (M.HERE / "results/quoted.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

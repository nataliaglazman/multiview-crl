"""Stage 474, more numbers counted again with recount474.py's own functions (no code of align474.py): after one full trip and a quarter trip, for
small + big: agreement as quoted for the paper, number by number, and a straight-line reader learned on one scan type's codes and used on the other's."""
import json

import numpy as np

import recount474 as R


def main():
    p, gw = R.people()
    train, new, y = np.flatnonzero(~p.held), np.flatnonzero(p.held), (p.y - p.y.mean(0)) / p.y.std(0)
    total, out = ((y[new] - y[new].mean(0)) ** 2).sum(0), {}
    for s in R.SEEDS:
        z = [R.alike(c, train) for c in np.load(R.O / f"local/big_{s}.npz")["clean"]]
        for t in (.25, 1):
            miss = spread = 0.
            r, wrong = [], np.zeros((4, y.shape[1]))
            for f, held in p.folds:
                a, b = np.intersect1d(new, f), np.intersect1d(new, held)
                (w0, _), (w1, _) = R.lines(z[0], z[1], train, a), R.lines(z[1], z[0], train, a)
                q = [R.alike(x, train) for x in (z[0] @ R.trips(w0 @ w1, t), z[1] @ R.trips(w1 @ w0, t))]
                g = R.ridge(q[0], q[1], train, b)
                miss, spread = miss + ((q[1][b] - g) ** 2).sum(), spread + ((q[1][b] - q[1][new].mean(0)) ** 2).sum()
                # the same trip with both codes in T1's numbers: T1's code half a trip, FLAIR's guess of T1's code (t = 1), or its fraction
                half = R.trips(w0 @ w1, t / 2)
                both = [z[0] @ half, z[1] @ w1 @ R.trips(w0 @ w1, (t - 1) / 2) if t == 1 else z[1] @ R.trips(w1 @ w0, t / 2)]
                if t == 1:
                    u = [R.alike(x, a)[b] for x in both]
                    r.append([np.corrcoef(i, j)[0, 1] for i, j in zip(*(x.T for x in u))])
                    m = [R.alike(x, f) for x in both]
                    for k, (i, j) in enumerate(((0, 0), (1, 1), (0, 1), (1, 0))):  # learned on, used on
                        both_rows = np.vstack([m[i], m[j]])
                        wrong[k] += ((y[b] - R.ridge(both_rows, np.vstack([y, y]), f, len(y) + b)) ** 2).sum(0)
            out[f"{s}|{t}"] = dict(quoted=float(1 - miss / spread))
            if t == 1:
                out[f"{s}|{t}"] |= dict(number=float(np.median(np.mean(r, 0))), **{k: float((1 - w / total) @ gw) for k, w in zip(("T1 on T1", "FLAIR on FLAIR", "T1 on FLAIR", "FLAIR on T1"), wrong)})
            print(s, t, {k: round(v, 4) for k, v in out[f"{s}|{t}"].items()}, flush=True)
    (R.HERE / "results/recount_b.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

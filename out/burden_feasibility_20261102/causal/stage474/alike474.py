"""Stage 474, looked at AFTER the results, described only: how alike are the two codes themselves, number by number (median correlation over the
512 numbers between a person's T1 code and FLAIR code, 272 new people, out of fold), along the trips path. After a step FLAIR's code is given in
T1's numbers (half of each trip). For codes whose numbers were never matched only the stepped ones make sense.   python alike474.py"""
import json

import numpy as np

import align474 as M

TRIPS = (0, .1, .25, .5, 1, 2)


def main():
    import look471 as L

    p, out = L.people(), {}
    train, new = np.flatnonzero(~p.held), np.flatnonzero(p.held)
    for k in ("one", "big", "small", "auto", "plain", "detail"):
        for s in M.SEEDS:
            z = [M.scaled(c, train) for c in np.load(M.O / f"local/{k}_{s}.npz")["clean"]]
            r = {t: [] for t in TRIPS}
            for fit, o in p.folds:
                a, b = np.intersect1d(new, fit), np.intersect1d(new, o)
                step = M.Step(z, train, a)
                for t in TRIPS:
                    q = [M.scaled(x, a)[b] for x in (z if t == 0 else step.change("trip", t / 2, shared=True))]
                    r[t].append([(x * y).mean() - x.mean() * y.mean() for x, y in zip(*(i.T for i in q))] / np.array([x.std() * y.std() for x, y in zip(*(i.T for i in q))]))
            for t in TRIPS:
                out.setdefault(f"{k}|{t}", []).append(float(np.median(np.mean(r[t], 0))))
        print(k, {t: np.round(out[f"{k}|{t}"], 3).tolist() for t in TRIPS}, flush=True)
    (M.HERE / "results/number_by_number.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

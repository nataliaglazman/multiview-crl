"""Stage 479, the second program for what stage 463's second program does not count: brightness and position of the networks of question 3 and of LD, their interval, question 1 in each study, and the words of questions 1 to 4
written again from the rules. Reader: recount463.py's own functions (centred, guess, interval), none of the first program's.   python recount479.py O ADNI [JOBS]        last line RECOUNT AGREES or RECOUNT DIFFERS"""
import json
import sys

import numpy as np
from joblib import Parallel, delayed

import recount463 as R   # reads O and ADNI from the same places of the command line

O, p = R.O, R.p


def inside(seen, pred, weight):
    """R2 with every study's own mean as the zero line, weights a person; mean over the columns."""
    rest = weight @ (seen - pred) ** 2
    total = sum(weight[g] @ seen[g] ** 2 - (weight[g] @ seen[g]) ** 2 / max(weight[g].sum(), 1) for g in R.groups)
    return float(np.mean(1 - rest / total))


def change(net, what):
    with np.load(O / f"changed/{net}.npz") as d, np.load(O / "changed/truth.npz") as t:
        code, truth = d[{"brightness": "curve", "position": "moved"}[what]], t[{"brightness": "curve", "position": "moved"}[what]]
    got = []
    for v in (0, 1):
        y = truth[v].reshape(len(p.study), -1)
        seen, pred = np.zeros(y.shape), np.zeros(y.shape)
        for fit, out in p.folds:
            z = R.centred(code[v], fit)
            z = R.centred(z / z[fit].std(0), fit)
            t = R.centred(y, fit)
            t = t / t[fit].std(0)
            seen[out], pred[out] = t[out], R.guess(z @ z.T, 512, fit, out, t[fit], R.GRID, ("left out",))["left out"]
        got.append([inside(seen, pred, w) for w in p.weight])
    return np.mean(got, 0)


def main():
    said, res = (json.loads((O / f"{f}.json").read_text()) for f in ("answer", "result"))
    jobs = [(f"{k}{s}", w) for k in "npl" for s in R.N.THREE for w in ("brightness", "position")]
    got = dict(zip(jobs, Parallel(n_jobs=int(sys.argv[3]) if sys.argv[3:] else 6)(delayed(change)(*j) for j in jobs)))
    of = lambda k, w: np.array([got[f"{k}{s}", w] for s in R.N.THREE])
    far = max(np.abs(of(k, w)[:, 0] - said["changes"][f"{R.N.NAME[k]}; {w}"][3]).max() for k in "npl" for w in ("brightness", "position"))
    d = of("n", "brightness") - of("p", "brightness")
    mean, low, high = R.interval(d)
    far = max(far, np.abs(np.array([mean, low, high]) - said["question 3, brightness"][:3]).max())
    place = of("n", "position")[:, 0].mean(), of("p", "position")[:, 0].mean()
    three = "OUT" if mean <= -.05 and high < 0 and (d[:, 0] < 0).all() and place[0] <= place[1] else "NOT OUT" if mean > -.05 and low > -.05 else "CAN'T TELL"
    m = sum((p.kind == k) / (p.kind == k).sum() for k in R.S.GROUPS) / 2
    pre = "" if res["penalty chosen"]["way"] == "left out" else "kept_"
    draws = lambda k, key: np.array([np.load(O / f"parts/{k}{s}.npz")[pre + key] @ m for s in R.N.THREE])   # the readings themselves are counted again by recount463.py
    diff = lambda a, b, key="all": (lambda x: (*R.interval(x), x[:, 0]))(draws(a, key) - draws(b, key))
    q1, q2, q4 = diff("n", "p"), diff("n", "l"), diff("n", "c")
    every = [diff("n", "p", f"study{s}") for s in np.unique(p.study)]
    one = ("HOLDS" if q1[0] >= .015 else "HOLDS, BUT SMALL") if q1[1] > 0 and (q1[3] > 0).all() else "DOES NOT HOLD" if q1[2] < .015 else "CAN'T TELL"
    two = "NOTHING LOST" if q2[0] > -.010 and q2[1] > -.015 else "COSTS READING" if q2[0] <= -.010 and q2[2] < 0 else "CAN'T TELL"
    four = R.verdict(*q4[:3], q4[3], "THE AUTOENCODER IS AHEAD: ", (("LEAD", .015),))
    again = {"question 1": one, "question 2": two, "question 3": three, "the repair": "THE REPAIR HOLDS IN OTHER STUDIES" if (one, two, three) == ("HOLDS", "NOTHING LOST", "OUT") else "TOLD QUESTION BY QUESTION", "question 4": four,
             "may say 'in each study'": len(every) == 4 and all(x[1] > 0 for x in every)}
    for (k, v), q in zip(said["question 1, by study"].items(), every):
        far = max(far, np.abs(np.array(q[:3]) - v).max())
    for k, q in (("question 1", q1), ("question 2", q2), ("question 4", q4)):
        far = max(far, np.abs(np.array(q[:3]) - said[k][:3]).max())
    same = not json.loads((O / "way.json").read_text())["usable"] or again == said["answers"]
    print("\n".join(f"{k}: {v}" for k, v in again.items()))
    print(f"largest distance to the first program {far:.1e}; the same words: {same}")
    print("RECOUNT AGREES" if far < 5e-4 and same else "RECOUNT DIFFERS")


if __name__ == "__main__":
    main()

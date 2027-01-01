"""Stage 480 (RULES.md): from shares to words. Imported by the scorer.
    python words480.py                 tests the words
    python words480.py worlds.jsonl    how the lines do on the made-up worlds of calibrate480.py (whole-brain codes that hold all factors, half, or a quarter, with and without things only one scan shows)"""
import json
import sys

import numpy as np

RISE, LACKS, TOP, NONE = .05, .35, .40, .75


def rises(d):
    """Question 1: share of the repaired code minus share of the usual one; d: (mean of three pairs of runs, low, high, [three pairs])."""
    mean, low, high, pairs = d
    if mean >= RISE and low > 0 and min(pairs) > 0:
        return "RAISES IT"
    if mean <= -RISE and high < 0 and max(pairs) < 0:
        return "LOWERS IT"
    return "NO RISE THAT COUNTS" if high < RISE else "CAN'T TELL"


def lacks(runs):
    """Question 2, for one repaired code; runs: three times (share, top of its interval, low end of: scrambled second run minus this code)."""
    if all(s <= LACKS and top < TOP and gap > 0 for s, top, gap in runs):
        return "STILL LACKS MUCH"
    return "NO SIGN OF IT" if sorted(s for s, _, _ in runs)[1] >= NONE else "IN BETWEEN"


def test():
    d = lambda m, half=.02: (m, m - half, m + half, [m - .01, m, m + .01])
    assert [rises(d(x)) for x in (.2, .06, .0, -.03, -.1, .045)] == ["RAISES IT", "RAISES IT", "NO RISE THAT COUNTS", "NO RISE THAT COUNTS", "LOWERS IT", "CAN'T TELL"]
    assert rises((.08, .02, .14, [.2, .06, -.02])) == "CAN'T TELL"
    assert lacks([(.18, .20, .08)] * 3) == "STILL LACKS MUCH" and lacks([(.18, .20, .08), (.36, .38, .08), (.2, .22, .08)]) == "IN BETWEEN"
    assert lacks([(.18, .20, -.01)] * 3) == "IN BETWEEN" and lacks([(.8, .9, .1), (.76, .8, .1), (.6, .7, .1)]) == "NO SIGN OF IT"
    print("WORDS TESTED")


def worlds(path):
    """One made-up run each, so three equal runs are assumed; a rise's interval is taken as .02 either way (stage 388's own intervals are about .015)."""
    r = [json.loads(line) for line in open(path)]
    share = lambda k: np.array([x[k]["share"] for x in r])
    names = {"complete": "holds all", "half": "holds half", "quarter": "holds a quarter"}
    print(f"{len(r)} made-up worlds\ncode | T1-FLAIR match of single numbers | share: lowest, mean, highest | stage 388's rule says 'lacks' | this stage's STILL LACKS MUCH")
    for k, name in names.items():
        for p, more in (("", ""), ("_private", " + things only one scan shows")):
            s = share(k + p)
            said = sum(x[k + p]["share"] <= LACKS and x[k + p]["top"] < TOP for x in r)
            print(f"{name}{more} | {np.mean([x['match'][k + p] for x in r]):.2f} | {s.min():.2f}, {s.mean():.2f}, {s.max():.2f} | {sum(x[k + p]['fires'] for x in r)} | {said}")
    print("against a usual code that holds a quarter | rise: lowest, mean, highest | RAISES IT")
    for k in ("quarter_private", "half_private", "complete_private"):
        up = share(k) - share("quarter")
        print(f"{names[k[:-8]]} + things only one scan shows | {up.min():+.2f}, {up.mean():+.2f}, {up.max():+.2f} | {sum(rises((u, u - .02, u + .02, [u] * 3)) == 'RAISES IT' for u in up)}")


if __name__ == "__main__":
    worlds(sys.argv[1]) if len(sys.argv) > 1 else test()

"""Stage 326, after the training length changed: what counting the better of two lengths does by chance. Exact binomial sums, no data.

Worst case: the two readings of a code (20,000 and 50,000 steps) are as good as two different codes. In truth they come from the same run, so
the real numbers lie between chance326.py's (the same) and these. Run: python chancelong326.py > chancelong.txt"""
from itertools import product

from chance326 import pmf


def lost(p, looks):
    """Two kinds of batches, `looks` independent readings each: at most 2 of 10 every time."""
    return sum(pmf(10, p)[:3]) ** (2 * looks)


def back(p, q):
    """Given back, for rates p and q of the two kinds of batches, two independent readings each, with the five extra seeds."""
    a, b, total = pmf(5, p), pmf(5, q), 0.0
    for i, j, k, m in product(range(6), repeat=4):  # kind one at the two lengths, kind two at the two lengths
        w = a[i] * a[j] * b[k] * b[m]
        one, two = max(i, j), max(k, m)
        if max(one, two) >= 4:
            total += w
        elif max(one, two) >= 2:
            x, y, more = (i, j, a) if one >= two else (k, m, b)
            below = lambda have: sum(more[: 8 - have])  # the extra five leave this length under 8 of 10
            total += w * (1 - below(x) * below(y))
    return total


if __name__ == "__main__":
    rates = [p / 100 for p in range(0, 101)]
    both = {p: 100 * lost(p, 2) * back(p, p) for p in rates}
    regions = {p: 100 * lost(p, 1) * back(p, p) for p in rates}
    print("No difference between the arms: 'lost' and yet 'given back', the largest chance over all true rates")
    print(f"   two independent readings for every code: {max(both.values()):.2f}% (at a rate of {max(both, key=both.get):.2f})")
    print(f"   two for the regions, one for the whole brain (the worst): {max(regions.values()):.2f}% (at a rate of {max(regions, key=regions.get):.2f})")
    print("'Lost' at a true rate in both arms, two independent readings: " + "; ".join(f"{p:.2f}: {100 * lost(p, 2):.0f}%" for p in (0.0, 0.05, 0.1, 0.2, 0.3)))
    print("'Given back' when one kind of batches holds it at the rate and the other never: " + "; ".join(f"{p:.2f}: {100 * back(p, 0.0):.0f}%" for p in (0.1, 0.3, 0.5, 0.7, 0.8, 0.9)))

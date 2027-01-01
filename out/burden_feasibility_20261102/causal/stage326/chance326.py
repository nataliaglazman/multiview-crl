"""Stage 326, before the rules: what the counts do by chance. Exact binomial sums, no data.

One feature. Whole brain: two arms (two kinds of batches) of ten codes. Regions: two arms of five codes; the better arm gets
five more codes if it holds the feature in 2 or 3 of five. Run: python chance326.py > chance.txt"""
from math import comb


def pmf(n, p):
    return [comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(n + 1)]


def lost(p):
    """Both whole-brain arms hold it in at most 2 of 10."""
    return sum(pmf(10, p)[:3]) ** 2


def read(p, q):
    """The regions' word when the two kinds of batches hold it at rates p and q: (given back, some seeds, not given back)."""
    a, b, more = pmf(5, p), pmf(5, q), None
    out = [0.0, 0.0, 0.0]
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            best, rate = max((i, p), (j, q))
            if best >= 4:
                out[0] += x * y
            elif best <= 1:
                out[2] += x * y
            else:
                for k, z in enumerate(pmf(5, rate)):
                    total = best + k
                    out[0 if total >= 8 else 2 if total <= 2 else 1] += x * y * z
    return out


def main():
    print("The pilot (five whole-brain codes; the strength stays if at most 1 holds sulcal width's own part):")
    print("   " + "; ".join(f"true rate {p:.2f}: stays in {100 * sum(pmf(5, p)[:2]):.0f}%" for p in (0.05, 0.1, 0.2, 0.3, 0.5, 0.7)))
    print("'Lost' (each whole-brain arm at most 2 of 10) at a true rate in both arms:")
    print("   " + "; ".join(f"{p:.2f}: {100 * lost(p):.0f}%" for p in (0.0, 0.05, 0.1, 0.2, 0.3, 0.5)))
    print("No difference: 'lost' and yet 'given back', when every arm holds it at the same true rate:")
    print("   " + "; ".join(f"{p:.2f}: {100 * lost(p) * read(p, p)[0]:.2f}%" for p in (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5)))
    print("   the largest over all rates: %.2f%%" % max(100 * lost(p / 200) * read(p / 200, p / 200)[0] for p in range(200)))
    print("The regions' word (given back / in some seeds / not given back) when one kind of batches holds it at the first rate and the other at the second:")
    for p, q in ((0.0, 0.0), (0.1, 0.1), (0.3, 0.0), (0.5, 0.0), (0.7, 0.0), (0.8, 0.0), (0.9, 0.0), (0.95, 0.0), (0.7, 0.7)):
        print(f"   {p:.2f} and {q:.2f}: " + " / ".join(f"{100 * v:.0f}%" for v in read(p, q)))
    print("If either of two regions is enough, each learning it at rate q on its own, a joined code holds it at 1 - (1 - q)^2:")
    print("   " + "; ".join(f"q {q:.2f} -> {1 - (1 - q) ** 2:.2f}" for q in (0.3, 0.5, 0.7)))


if __name__ == "__main__":
    main()

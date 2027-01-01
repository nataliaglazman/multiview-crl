"""Stage 302, before the rules: what the pilot and the ten-code rules do by chance. Exact binomial sums, no data.

Run: python chance302.py > chance.txt"""
from itertools import product
from math import comb

from scipy.stats import fisher_exact

N, PILOT = 10, 5


def binom(k, n, p):
    return comb(n, k) * p**k * (1 - p) ** (n - k)


def passes(region, whole):
    """R2: Fisher's exact test, one side, p below .025, ten codes an arm."""
    return fisher_exact([[region, N - region], [whole, N - whole]], alternative="greater")[1] < 0.025


def pilot(p):
    return sum(binom(k, PILOT, p) for k in (0, 1))


def main():
    print("The pilot (five codes; the rung is used if at most 1 holds the spot's own part):")
    for p in (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7):
        print(f"   true rate {p:.2f}: the rung is used in {100 * pilot(p):.0f}% of cases")
    print("R2, smallest region count that passes against each whole-brain count (ten codes an arm):")
    print("   " + ", ".join(f"{w} -> {min((r for r in range(N + 1) if passes(r, w)), default='none')}" for w in range(7)))
    print("Whole brain W at rate a, each region arm at rate b (the two region arms independent):")
    print("   a     b    | W 'not learned' | one arm passes R2 | either arm passes | 'holds' (W 0-2, an arm 8-10)")
    for a, b in ((0.1, 0.1), (0.2, 0.2), (0.4, 0.4), (0.05, 0.9), (0.1, 0.9), (0.2, 0.9), (0.2, 0.8), (0.3, 0.9), (0.4, 0.9), (0.2, 0.5)):
        low = sum(binom(w, N, a) for w in range(3))
        one = sum(binom(w, N, a) * binom(r, N, b) for w, r in product(range(N + 1), repeat=2) if passes(r, w))
        none_given_w = [sum(binom(r, N, b) for r in range(N + 1) if not passes(r, w)) for w in range(N + 1)]
        either = sum(binom(w, N, a) * (1 - none_given_w[w] ** 2) for w in range(N + 1))
        high = sum(binom(r, N, b) for r in (8, 9, 10))
        holds = low * (1 - (1 - high) ** 2)
        print(f"   {a:.2f}  {b:.2f} | {100 * low:5.1f}%          | {100 * one:5.1f}%            | {100 * either:5.1f}%            | {100 * holds:5.1f}%")
    print("The region arms' control and the small-crop arm: at least 8 of ten codes hold a part:")
    for p in (0.95, 0.9, 0.8, 0.5):
        print(f"   true rate {p:.2f}: {100 * sum(binom(k, N, p) for k in (8, 9, 10)):.1f}%")


if __name__ == "__main__":
    main()

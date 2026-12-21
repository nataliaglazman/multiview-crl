"""Stage 295: what chance alone gives for the rules' cuts (exact binomial sums, no simulation, no data).

Written before the rules were fixed, to choose their cuts; rules in causal/stage295/NOTES.md. Ten seeds per cell.

    python chance295.py > chance.txt

1. R1's word for one cell of ten codes: 0-2 held "not learned", 3-7 "in some seeds", 8-10 "learned".
2. R2: Fisher's exact test, one side, complete codes at 10 units against 8 units, pooled over 1-3 doses.
3. R3's count condition: at least two incomplete 8-unit codes at a dose.
"""

from itertools import product

from scipy.stats import binom, fisher_exact

N = 10


def word(k):
    return "not learned" if k <= 2 else ("learned" if k >= 8 else "in some seeds")


def r1():
    print("1. R1's word for one cell (ten codes), by the true rate of holding the part")
    print("   rate   not learned   in some seeds   learned")
    for p in (0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 1.0):
        w = {"not learned": 0.0, "in some seeds": 0.0, "learned": 0.0}
        for k in range(N + 1):
            w[word(k)] += binom.pmf(k, N, p)
        print(f"   {p:4.2f}   {w['not learned']:11.3f}   {w['in some seeds']:13.3f}   {w['learned']:7.3f}")


def r2_power(p8, p10, doses):
    """P(Fisher one-sided p < .05, more complete at 10 units) with ``doses`` doses pooled, ten codes per cell."""
    n = N * doses
    total = 0.0
    for a, b in product(range(n + 1), repeat=2):  # a complete at 8 units, b at 10 units
        pr = binom.pmf(a, n, p8) * binom.pmf(b, n, p10)
        if pr < 1e-12 or b <= a:
            continue
        if fisher_exact([[b, n - b], [a, n - a]], alternative="greater")[1] < 0.05:
            total += pr
    return total


def r2():
    print("\n2. R2: P(the wider code is complete more often), Fisher one side p < .05")
    print("   complete at 8 / 10 units     1 dose   2 doses   3 doses")
    for p8, p10 in ((0.6, 0.6), (0.8, 0.8), (0.95, 0.95), (0.6, 0.95), (0.6, 1.0), (0.5, 0.95), (0.4, 0.95),
                    (0.6, 0.8), (0.3, 0.9)):
        cells = "   ".join(f"{r2_power(p8, p10, d):6.3f}" for d in (1, 2, 3))
        kind = "no width effect" if p8 == p10 else "width effect   "
        print(f"   {p8:4.2f} / {p10:4.2f}  {kind}   {cells}")
    print("   the main bank itself: 6 of 10 at 8 units against 15 of 15 at 10 units, p = "
          f"{fisher_exact([[15, 0], [6, 4]], alternative='greater')[1]:.3f}")
    print("   smallest gaps that pass with one dose (complete at 8 -> at 10):",
          ", ".join(f"{a}->{b}" for a in range(N + 1) for b in (9, 10)
                    if fisher_exact([[b, N - b], [a, N - a]], alternative="greater")[1] < 0.05
                    and fisher_exact([[b, N - b], [a + 1, N - a - 1]], alternative="greater")[1] >= 0.05))


def r3():
    print("\n3. R3 needs two incomplete 8-unit codes at a dose: P(at least two of ten incomplete)")
    for p in (0.4, 0.6, 0.7, 0.8, 0.9):
        print(f"   complete rate {p:4.2f}: {1 - binom.cdf(1, N, 1 - p):.3f}")


if __name__ == "__main__":
    r1()
    r2()
    r3()

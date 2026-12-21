"""Stage 296: what chance alone gives for the rules' cuts (exact binomial sums; no data, no code read).

Written before the rules were fixed; rules in causal/stage296/NOTES.md. Ten codes per arm; four arms: the whole
brain at 9 and 11 units (W9, W11) and the region with 31-neighbour and with random batches (Rn, Rr).

    python chance296.py > chance.txt
"""

from itertools import product

from scipy.stats import binom, fisher_exact

N = 10


def word(k):
    return "not learned" if k <= 2 else ("learned" if k >= 8 else "in some seeds")


def p_word(rate, w):
    return sum(binom.pmf(k, N, rate) for k in range(N + 1) if word(k) == w)


def reading_one(rate_w, rate_r, clean):
    """P(W9 and W11 'not learned', and the region 'learned'): clean = Rn itself; otherwise either region arm."""
    region = p_word(rate_r, "learned")
    if not clean:
        region = 1 - (1 - region) ** 2
    return p_word(rate_w, "not learned") ** 2 * region


def r2(rate_w, rate_r):
    """P(Fisher one side p < .025, a region arm against W11) for one arm, and for either of the two arms."""
    one = 0.0
    for a, b in product(range(N + 1), repeat=2):  # a held in W11, b in the region's arm
        if b > a and fisher_exact([[b, N - b], [a, N - a]], alternative="greater")[1] < 0.025:
            one += binom.pmf(a, N, rate_w) * binom.pmf(b, N, rate_r)
    return one


def main():
    print("1. Reading 1 (the whole brain 'not learned' at both widths, the region 'learned'), by the true rates")
    print("   whole / region   the same-command arm (Rn)   either region arm")
    for rw, rr in ((0.5, 0.5), (0.3, 0.3), (0.7, 0.7), (0.2, 0.6), (0.05, 0.9), (0.1, 0.9), (0.0, 1.0), (0.2, 0.8)):
        kind = "no difference" if rw == rr else "the region more"
        print(f"   {rw:4.2f} / {rr:4.2f}  {kind:15s}   {reading_one(rw, rr, True):8.4f}            "
              f"{reading_one(rw, rr, False):8.4f}")
    print("\n2. R2: P(one region arm beats W11, Fisher one side p < .025)")
    for rw, rr in ((0.5, 0.5), (0.2, 0.2), (0.8, 0.8), (0.5, 0.9), (0.3, 0.9), (0.1, 0.9), (0.5, 1.0)):
        one = r2(rw, rr)
        kind = "no difference" if rw == rr else "the region more"
        print(f"   {rw:4.2f} / {rr:4.2f}  {kind:15s}   one arm {one:6.3f}   at most, either arm {min(1, 2 * one):6.3f}")
    pairs = [f"{a}->{b}" for a in range(N + 1) for b in range(N + 1)
             if b > a and fisher_exact([[b, N - b], [a, N - a]], alternative="greater")[1] < 0.025
             and (b == a + 1 or fisher_exact([[b - 1, N - b + 1], [a, N - a]], alternative="greater")[1] >= 0.025)]
    print("   smallest gaps that pass (held in W11 -> held in the region):", ", ".join(pairs))
    print("\n3. The control (brain's own part held in at least 8 of the arm's ten codes), by its true rate")
    for rate in (0.5, 0.8, 0.9, 0.95, 1.0):
        print(f"   {rate:4.2f}: passes {p_word(rate, 'learned'):.3f}")


if __name__ == "__main__":
    main()

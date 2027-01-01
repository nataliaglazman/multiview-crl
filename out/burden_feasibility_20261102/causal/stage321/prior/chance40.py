"""Stage 321, before the longer runs (NOTES.md, "Longer runs"): how often would each verdict come up? A minute's arithmetic on
the steps at which the 20,000-step runs found burden (why321.txt, A); no training, no codes.

If burden is only late, a run's step T is drawn from one of two shapes, each fitted to the runs seen so far, those that had not
found it by 20,000 counted as "later than 20,000":
  lognormal   delays spread around a typical one
  steady      after step 10,000 every further step has the same small chance (the worst case for a longer run)
Five new runs, 40,000 steps: found = T <= 40,000. Verdicts as in NOTES.md.
"""

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

END, LONG, START = 20.0, 40.0, 10.0  # thousands of steps
SEEN = {"F at 0": [13.116] + [None] * 4, "F at .3": [18.517, 16.580] + [None] * 3, "F at .6": [19.288, 15.528, 16.872] + [None] * 2}


def lognormal(times):
    found = np.log([t for t in times if t is not None])
    late = sum(t is None for t in times)

    def cost(p):
        m, s = p[0], np.exp(p[1])
        return -(norm.logpdf(found, m, s).sum() + late * norm.logsf(np.log(END), m, s) - 0.5 * ((p[1] - np.log(0.3)) / 0.5) ** 2)

    m, s = minimize(cost, [3.0, np.log(0.3)], method="Nelder-Mead").x  # a weak pull of the spread to .3
    return lambda rng, shape: np.exp(rng.normal(m, np.exp(s), shape)), f"typical step {np.exp(m):.0f},000, spread {np.exp(s):.2f}"


def steady(times):
    exposed = sum((END if t is None else t) - START for t in times)
    rate = sum(t is not None for t in times) / exposed
    return lambda rng, shape: START + rng.exponential(1 / rate, shape), f"{rate * 100:.1f}% per 1,000 steps"


def verdict(t):
    """t: studies x 5 runs -> the share of studies with each verdict."""
    at20, at40 = t <= END, t <= LONG
    unread = (~at20).sum(1) <= 1
    late = ~unread & (at40.sum(1) >= 4)
    no = ~unread & ~late & ((at40 & ~at20).sum(1) == 0)
    return {"cannot be read": unread, "late": late, "not by 40,000": no, "partly": ~(unread | late | no)}


rng = np.random.default_rng(321)
pooled = sum(SEEN.values(), [])
for name, times in (("the five runs at 0", SEEN["F at 0"]), ("all fifteen runs at .6, .3 and 0", pooled)):
    for shape in (lognormal, steady):
        draw, text = shape(times)
        share = verdict(draw(rng, (200000, 5)))
        print(f"{name:34s}{shape.__name__:10s} ({text}): " + ", ".join(f"{k} {v.mean():.0%}" for k, v in share.items()))

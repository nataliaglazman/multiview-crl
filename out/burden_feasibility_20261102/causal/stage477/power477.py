"""Experiment 1: how often do the words come out by chance or as wished, with three seeds and 431 people? Stage 364's own noise: people SE of a paired gap .031, seeds' SD of a gap .040 (SE .023 of three)."""
import numpy as np
from scipy import stats
rng = np.random.default_rng(1); R = 40000; SEP, SDS = .031, .040
def words(gain, level, sds=SDS, floor=None):
    each = gain + rng.normal(0, sds, (R, 3)); people = rng.normal(0, SEP, R); g = each.mean(1) + people
    s2 = SEP**2 * rng.chisquare(430, R) / 430; l2 = each.var(1, ddof=1) / 3; v = s2 + l2; df = v**2 / (s2**2/430 + l2**2/2)
    h = stats.t.ppf(.975, df) * np.sqrt(v); lo, hi = g - h, g + h; reads = level + (each - gain) * .7 + people[:, None] * .7
    up = (g >= .10) & (lo > 0) & (each + people[:, None] > 0).all(1)
    return dict(raised=up.mean(), retained=(up & (reads >= .40).all(1)).mean(), no_gain=((hi < .10)).mean(), width=np.median(h))
for name, gain, level in (("nothing gained, FLAIR stays .30", 0, .30), ("nothing gained, T1 stays -.10", 0, -.10), ("FLAIR .30 to .40", .10, .40), ("FLAIR .30 to .45", .15, .45), ("FLAIR .30 to .50", .20, .50), ("FLAIR .30 to .60", .30, .60), ("T1 -.10 to .05", .15, .05), ("T1 -.10 to .45", .55, .45), ("T1 -.10 to .50", .60, .50)):
    w = words(gain, level); print(f"{name:34s}", {k: round(float(x), 3) for k, x in w.items()})

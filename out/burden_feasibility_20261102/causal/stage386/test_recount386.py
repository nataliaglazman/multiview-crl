"""Both programs' readers on made-up people, every way and input: largest difference in a measure's R2.   python test_recount386.py"""
import sys

import numpy as np

import recount386 as R
import ways386 as W

r = np.random.default_rng(3)
t = r.standard_normal((700, 40))
a, b = (np.tanh(t @ r.standard_normal((40, 512)) * .3) + r.standard_normal((700, 512)) for _ in "ab")
y = t @ r.standard_normal((40, 12)) + 4 * r.standard_normal((700, 12))
f, h = slice(0, 560), slice(560, 700)
r2 = lambda p: 1 - ((y[h] - p) ** 2).sum(0) / ((y[h] - y[h].mean(0)) ** 2).sum(0)  # noqa: E731
for way in (sys.argv[1:] or W.WAYS):
    for how in W.INPUTS:
        one, two = W.predict(way, how, a[f], b[f], a[h], b[h], y[f]), R.read(way, how, a[f], b[f], a[h], b[h], y[f])
        far = np.abs(r2(one) - r2(two)).max()
        print(f"{way} {how:8s} mean R2 {r2(one).mean():.4f}; largest difference {far:.1e}", flush=True)
        assert far < .002
print("BOTH PROGRAMS AGREE")

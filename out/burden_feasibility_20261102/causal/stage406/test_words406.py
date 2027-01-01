"""Stage 406: the words at their thresholds, and the drawing of pairs."""
import numpy as np

import read406 as R

up, five, four = [.03] * 6, [.03] * 5 + [-.01], [.05] * 4 + [0, -.01]
H, N, C = "HOLDS", "DOES NOT HOLD", "CAN'T TELL"
for lead, pairs, want in (((.02, .001, .04), up, H), ((.02, .001, .04), five, H), ((.03, .001, .04), four, C), ((.0199, .001, .04), up, C), ((.02, 0, .04), up, C), ((.01, -.01, .0199), up, N), ((.01, .005, .0199), up, N), ((.01, -.01, .02), up, C), ((-.05, -.06, -.04), up, N)):
    assert R.word1(lead, pairs) == want, (lead, pairs, want)
assert [R.word2(x) for x in ((.01, .0001, .02), (.01, 0, .02), (-.02, -.03, -.01))] == ["YES", C, C]
assert [R.word3(x) for x in ((.02, .001, .03), (.0199, .01, .03), (.01, .005, .0199), (.03, 0, .05))] == ["LESS BIAS", C, "NO GAIN WORTH HAVING", C]
r = np.random.default_rng(0)
x = r.normal(size=(6, 1001))
assert np.allclose(R.over_pairs(x + .5) - R.over_pairs(x), .5) and np.isclose(R.over_pairs(x)[0], x[:, 0].mean())
assert np.allclose(R.over_pairs(np.repeat(x[:1], 6, axis=0)), x[0])  # six equal pairs: only the people vary
flat = np.repeat(np.arange(6.0)[:, None], 1001, axis=1)
v = R.over_pairs(flat)
assert abs(v[1:].std() - flat[:, 0].std() / 6**.5) < .05  # the pairs' own spread is in the interval
print("WORDS PASS")

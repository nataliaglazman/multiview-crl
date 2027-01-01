"""Stage 364: the rule's words and its interval, case by case, on made-up reads.   PYTHONPATH=../stage355 python test_judge364.py"""
import numpy as np

import score364 as S

r = np.random.default_rng(0)
noise = r.standard_normal((1, 1000))
noise = (noise - noise.mean()) / noise.std(ddof=1)


def reads(values, sd):
    return np.concatenate([np.array(values, float)[:, None], np.array(values, float)[:, None] + sd * noise], axis=1)


def word(con, ae, sd=0.03, start=(0.0, 0.0)):
    return S.judge(reads(con, sd), reads(ae, 0.0), start)


x = word([0.30, 0.34, 0.32], [0.0, 0.0, 0.0])
v, luck = 0.03**2, 0.0004 / 3
df = (v + luck) ** 2 / (v**2 / 430 + luck**2 / 2)
from scipy import stats
assert abs(x["gap"] - 0.32) < 1e-12 and abs(x["df"] - df) < 1e-6 and abs(x["high"] - 0.32 - stats.t.ppf(0.975, df) * (v + luck) ** 0.5) < 1e-9 and x["word"] == "contrastive leads"
assert word([0.30, 0.34, 0.32], [0, 0, 0], start=(0.25, 0.25))["word"] == "cannot tell"  # not .10 above the untrained networks
assert word([0, 0, 0], [0.30, 0.34, 0.32])["word"] == "the autoencoder leads"
assert word([0, 0, 0], [0.30, 0.34, 0.32], start=(0.3, 0.3))["word"] == "cannot tell"
assert word([0.02, 0.01, 0.03], [0, 0, 0], sd=0.01)["word"] == "no difference that counts"
assert word([0.09, 0.09, 0.09], [0, 0, 0], sd=0.01)["word"] == "cannot tell"  # the interval passes .10
assert word([0.6, 0.6, -0.01], [0, 0, 0])["word"] == "cannot tell"  # one seed the other way
assert word([0.9, 0.05, 0.1], [0, 0, 0])["word"] == "cannot tell"  # three seeds too far apart
assert abs(word([0.3, 0.3, 0.3], [0, 0, 0])["df"] - 430) < 1e-6
print("JUDGE TEST PASSES")

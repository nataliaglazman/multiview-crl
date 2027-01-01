"""Stage 332: tests of the reader.   python -m unittest -v test_read332   (in this folder)"""
import unittest

import numpy as np
import torch
from sklearn.model_selection import KFold

import read332 as R

torch.set_num_threads(1)


def plainly(code, own):
    """The same reader written out step by step, without anything done side by side."""
    norm = lambda a: (a - a.mean(0)) / a.std(0)
    x, y = norm(code), norm(own)
    apart = ((x[:, None] - x[None]) ** 2).sum(2)
    out = np.empty_like(y)
    for train, test in KFold(5, shuffle=True, random_state=0).split(x):
        for j in range(y.shape[1]):
            best = (-np.inf,)
            for alpha in R.ALPHAS:
                for c in R.WIDTHS:
                    k = np.exp(-c / x.shape[1] * apart)
                    r2 = []
                    for a, b in KFold(3).split(train):
                        i, o = train[a], train[b]
                        answer = k[np.ix_(o, i)] @ np.linalg.solve(k[np.ix_(i, i)] + alpha * np.eye(len(i)), y[i, j])
                        r2.append(1 - ((answer - y[o, j]) ** 2).sum() / ((y[o, j] - y[o, j].mean()) ** 2).sum())
                    if np.mean(r2) > best[0]:
                        best = (np.mean(r2), alpha, k)
            _, alpha, k = best
            out[test, j] = k[np.ix_(test, train)] @ np.linalg.solve(k[np.ix_(train, train)] + alpha * np.eye(len(train)), y[train, j])
    return 1 - ((y - out) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)


class Reader(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.own = rng.uniform(-1.7, 1.7, (180, 3))
        a, b, _ = self.own.T   # the third part is not in the code
        self.code = np.column_stack([np.tanh(a) + .3 * b, a * .5 - b ** 3 / 4, a + b + .3 * rng.standard_normal(180), rng.standard_normal(180)]) * [1, 10, .1, 1] + 5

    def test_equals_the_plain_version(self):
        np.testing.assert_allclose(R.read(self.code, self.own), plainly(self.code, self.own), atol=1e-8)

    def test_what_is_in_the_code_is_read_and_what_is_not_is_not(self):
        got = R.read(self.code, self.own)
        self.assertGreater(got[:2].min(), .9); self.assertLess(got[2], .05)

    def test_the_size_of_the_code_does_not_matter(self):
        np.testing.assert_allclose(R.read(self.code * [3, -1, 100, .01] - 7, self.own), R.read(self.code, self.own), atol=1e-8)


if __name__ == "__main__":
    unittest.main()

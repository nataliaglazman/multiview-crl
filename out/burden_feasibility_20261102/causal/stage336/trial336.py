"""score336.py on made-up people and measures (trial of job_score.sh on the PC only): stage 313's stand-ins, with the people split as the
real ones are (training first)."""
import sys

import trial_run  # noqa: F401  (stage 313's: made-up table, 300 + 140 people)

import both304 as B
import score336 as S

n_fit, n_new = 190, 90
_table = B.table


def table(name, ids, a):
    import numpy as np

    names, _, _, cov, seed = _table(name, ids, a)
    rows = np.concatenate([np.arange(n_fit), 300 + np.arange(n_new)])
    import score313 as Z

    with np.load(Z.paths(a.adni)["R1"][42][0]) as d:
        z = np.concatenate([d["code_train"], d["code_val"], d["code_test"]], axis=1)[0]
    rng = np.random.default_rng(5)
    y = z @ rng.standard_normal((512, 12)) + 8 * rng.standard_normal((len(z), 12))
    return names, rows, y[rows], cov, seed


B.table, S.FIT_PEOPLE = table, (n_fit, n_new)
if __name__ == "__main__":
    S.main()

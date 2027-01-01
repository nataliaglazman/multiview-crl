"""score315.py with stage 313's made-up label table in place of ADNI's (trial of job_score.sh only)."""
import sys

import numpy as np

import score313 as Z
import score315 as Q

Z.PEOPLE = (300, 140)  # the split's worker processes import this file too, so they see it
if sys.argv[1] == "read":
    import both304 as B

    def table(name, ids, a):  # stage 313's trial_run.py: measures that the codes can read
        n = sum(len(i) for i in ids)
        with np.load(Z.paths(a.adni)["R1"][42][0]) as d:
            z = np.concatenate([d["code_train"], d["code_val"], d["code_test"]], axis=1)[0]
        rng = np.random.default_rng(5)
        y = z @ rng.standard_normal((512, 12)) + 8 * rng.standard_normal((n, 12))
        rows = np.sort(rng.choice(n, int(.633 * n), replace=False))
        return [f"M{i}" for i in range(11)] + [Z.LESION], rows, y[rows], None, 281

    B.table = table
if __name__ == "__main__":  # the split starts worker processes that import this file
    Q.main()

"""score313.py with made-up label tables in place of ADNI's (trial of job_score.sh only)."""
import os
import sys

import numpy as np

import score313 as Z
import split311 as X

X.RES, X.RES_BLOCK = 32, 16
if os.environ.get("S313_SIZE", "small") == "small":  # the split's worker processes import this file too, so they see it
    Z.PEOPLE = (300, 140)
if sys.argv[1] in ("split", "read"):
    import both304 as B
    import score311 as S

    S.MASK_SCANS = 16

    def table(name, ids, a):
        n = sum(len(i) for i in ids)
        with np.load(Z.paths(a.adni)["R1"][42][0]) as d:  # measures that the codes can read
            z = np.concatenate([d["code_train"], d["code_val"], d["code_test"]], axis=1)[0]
        rng = np.random.default_rng(5)
        y = z @ rng.standard_normal((512, 12)) + 8 * rng.standard_normal((n, 12))
        rows = np.sort(rng.choice(n, int(.633 * n), replace=False))
        return [f"M{i}" for i in range(11)] + [Z.LESION], rows, y[rows], None, 281

    def families(a, ids, sharp):
        n, rng = sum(len(i) for i in ids), np.random.default_rng(6)
        return {k: (np.arange(n), rng.standard_normal((n, 5))) for k in ("scanner settings", "sharpness", "FreeSurfer")}

    B.table, S.families = table, families
if __name__ == "__main__":  # the split starts worker processes that import this file
    Z.main()

import json
import unittest
from unittest.mock import patch

import numpy as np

import score270 as S


class Summary(unittest.TestCase):
    def test_fixed_codes_end_to_end(self):
        rng = np.random.default_rng(270)
        y = rng.normal(size=(60, 7))
        fits = {}
        folds = S.T.fold_list(len(y))
        for s in S.P.SEEDS:
            for v in S.P.VIEWS:
                x = y[:, :4] + .3*rng.normal(size=(60, 4))
                fits[f"10k_s{s}", v] = S.R.cross_fit(x, y, folds)
        counts = {"whole": 4, "own": 3}
        result = S.summarize(fits, y, 35, ["10k"], counts)
        # Independent calculation from the single-view predictions, never concatenate codes.
        for m in S.R.METHODS:
            raw = [np.mean([S.A.r2(y[35:, :4], fits[f"10k_s{s}", v][0][m][35:, :4])
                            for v in S.P.VIEWS], axis=0) for s in S.P.SEEDS]
            self.assertAlmostEqual(result["whole"]["10k"]["scores"][m]["point"], np.median(raw, axis=0).mean())
        old, wide = ({t: {"10k": result[t]["10k"]["scores"][m]["point"]} for t in counts}
                     for m in ("original", "wide"))
        with patch.object(S.E, "COUNTS", counts), patch.object(S.E, "STEPS", ["10k"]), \
             patch.object(S.E, "BASE", old), patch.object(S, "WIDE", wide):
            txt = S.report(json.loads(json.dumps(result, allow_nan=False)))
            self.assertIn("joint minus wide", txt)
            wide["own"]["10k"] += .001
            with self.assertRaisesRegex(ValueError, "baseline"):
                S.check(result)

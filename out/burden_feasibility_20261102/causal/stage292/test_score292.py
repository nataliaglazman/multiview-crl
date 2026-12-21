import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import paired_inputs as base
import score292 as s


def world(redundant=False):
    rng = np.random.default_rng(17)
    x, z = rng.normal(size=(2, 110, 2))
    if redundant:
        z = x
    codes = {}
    for family, signal in zip(("R", "A"), (x, z)):
        for key in s.labels.LABS[family]:
            codes[key] = np.stack([np.tile(signal, (1, 2)) + 0.01 * rng.normal(size=(110, 4)) for _ in range(2)])
    y = x + z
    groups = [base.Targets(np.arange(110), ["a", "b"], [k, k], y) for k in ("whole", "own")]
    return codes, groups


class TestMixed(unittest.TestCase):
    def test_matching(self):
        codes, _ = world()
        reps, arms = s.combine(codes, 70, 4)
        self.assertEqual(len(reps), 18)
        for lab in arms["RA"]:
            left, right = lab.split("+")
            self.assertNotEqual(left.split("_")[-1], right.split("_")[-1])
            np.testing.assert_allclose(reps[lab][4][:, :, :2], base.components(codes[left], 70, 2)[:, 70:])
        with self.assertRaises(ValueError):
            s.combine(codes, 70, 6)

    def test_real_reader(self):
        for redundant in [False, True]:
            codes, groups = world(redundant)
            with patch.object(s, "reference", return_value={}):
                result = s.analyse(codes, groups, 70, None, width=4)
            self.assertEqual(
                result["verdict"], "no useful gain at .01" if redundant else "complementary for anatomy"
            )
            self.assertEqual(len(result["features"]), 4)
            json.dumps(result, allow_nan=False)

    @patch.object(s, "reference", return_value={})
    def test_resume(self, reference):
        codes, groups = world()
        groups.append(base.Targets(np.arange(110), ["c"], ["clinical"], groups[0].y[:, :1].copy()))
        clean = s.analyse(codes, groups, 70, None, width=4)
        real = s.score_group

        def interrupt(index, *args):
            if index == 2:
                raise InterruptedError
            return real(index, *args)

        with TemporaryDirectory() as folder:
            output = Path(folder)

            def run():
                return s.analyse(codes, groups, 70, None, width=4, checkpoint_dir=output)

            with patch.object(s, "score_group", side_effect=interrupt), self.assertRaises(InterruptedError):
                run()
            self.assertEqual(len(list(output.glob("group_*.json"))), 2)
            self.assertEqual(json.loads((output / "anatomy.json").read_text())["primary"], clean["primary"])
            with patch.object(s, "score_group", wraps=real) as compute:
                self.assertEqual(run(), clean)
                self.assertEqual([c.args[0] for c in compute.call_args_list], [2])
            with patch.object(s, "score_group", side_effect=AssertionError):
                self.assertEqual(run(), clean)
            path = output / "group_001.json"
            saved = json.loads(path.read_text())
            saved["result"]["features"].pop()
            path.write_text(json.dumps(saved))
            with self.assertRaisesRegex(ValueError, "damaged checkpoint"):
                run()
            groups[-1].y[0, 0] += 1
            with self.assertRaisesRegex(ValueError, "inputs changed"):
                run()

    def test_checkpoint_guards(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "group_000.json"
            for bad in ("000_S_0000", np.nan):
                with self.assertRaises(ValueError):
                    s.publish(path, dict(value=bad))
            self.assertFalse(path.exists())

    def test_reference(self):
        codes, groups = world()
        scores = {k: np.ones((1, 2)) for k in ("R", "A")}
        image = base.as_rep(codes["Rstop_s42"], 70)
        with self.assertRaisesRegex(ValueError, "stage 281 reference"):
            s.reference("whole", image, groups[0], 70, scores)

    def test_paired_best(self):
        scores = {k: np.full(1001, 0.2) for k in s.CONTROLS}
        scores["RR"][1::2] = 0.32
        scores["AA"][2::2] = 0.32
        scores["RA"] = np.full(1001, 0.3)
        result = s.compare(scores, np.full(6, 0.3), True)
        self.assertAlmostEqual(result["gain"]["ci"][1], -0.02)
        self.assertEqual(result["verdict"], "worse")
        scores["RA"][:] = 0.4
        self.assertEqual(s.compare(scores, np.array([0.4] * 3 + [0.1] * 3), True)["verdict"], "unresolved")

    def test_invalid_draws(self):
        scores = {k: np.full(1001, 0.2) for k in s.CONTROLS}
        scores["RA"] = np.full(1001, 0.4)
        runs = np.full(6, 0.4)
        self.assertTrue(s.compare(scores, runs)["candidate"])
        scores["R"][1:52] = np.nan
        self.assertFalse(s.compare(scores, runs)["candidate"])
        with self.assertRaises(ValueError):
            s.compare(scores, runs, True)

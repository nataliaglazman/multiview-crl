"""Checks on made-up inputs and, when present, saved simulations. No cluster access."""

import io
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

import aggregate389
import extract389
import pool389
import precision389
import report389


class PoolTest(unittest.TestCase):
    def test_averaging_repeats_the_original_reader(self):
        from unittest.mock import patch

        previous = aggregate389.HERE.parent
        with patch.object(
            sys, "path", [str(previous / "stage313/score"), str(previous / "stage311"), *sys.path]
        ):
            import score313
        rng = np.random.default_rng(27)
        train = rng.normal(size=(2, 100, 6)).astype("f")
        new = rng.normal(size=(2, 20, 6)).astype("f")
        train[1] += 12
        new[1] += 12
        expected = score313.averaged(("R1", 6, None, train, new))
        fit, held = pool389.average_scans(train, new)
        np.testing.assert_array_equal(fit, expected[-2][0])
        np.testing.assert_array_equal(held, expected[-1][0])
        np.testing.assert_array_equal(held[:1], pool389.average_scans(train, new[:, :1])[1])
        with self.assertRaises(ValueError):
            pool389.average_scans(train, new[:1])

    def test_trios(self):
        groups = [pool389.trio(i) for i in range(10)]
        self.assertEqual(groups[-1], [9, 0, 2])
        self.assertEqual(len({frozenset(g) for g in groups}), 10)
        self.assertTrue(all(len(set(g)) == 3 for g in groups))
        np.testing.assert_array_equal(np.bincount(np.ravel(groups)), [3] * 10)

    def test_projection_against_explicit_join(self):
        rng = np.random.default_rng(389)
        train = rng.normal(size=(3, 2, 160, 4)) + np.arange(3)[:, None, None, None]
        test = rng.normal(size=(3, 2, 20, 4))
        fitted = pool389.fit(train)
        x, y = [], []
        for run, new in zip(train, test):
            z = run - run.mean(1, keepdims=True)
            cov = z.transpose(0, 2, 1) @ z / 160
            val, vec = np.linalg.eigh(cov)
            inv = (
                vec
                @ (np.eye(4) / np.sqrt(val + 0.01 * val.mean(1, keepdims=True))[:, None])
                @ vec.transpose(0, 2, 1)
            )
            x.append(z @ inv)
            y.append((new - run.mean(1, keepdims=True)) @ inv)
        first, second = np.concatenate(x, axis=2)
        a, _, bt = np.linalg.svd(first.T @ second)
        for i, basis in enumerate((a, bt.T)):
            expected = np.concatenate(y, axis=2)[i] @ basis[:, :4]
            out = pool389.project(fitted[i], test[:, i])
            np.testing.assert_allclose(out @ out.T, expected @ expected.T, atol=1e-9)
            np.testing.assert_allclose(out[:1], pool389.project(fitted[i], test[:, i, :1]))

    def test_shared_signal_and_other_view(self):
        rng = np.random.default_rng(71)
        latent = rng.standard_normal((800, 3))
        rotation = np.linalg.qr(rng.normal(size=(3, 2, 3, 3)))[0]
        both = latent @ rotation
        models = pool389.fit(both[:, :, :700])
        new = both[:, :, 700:].copy()
        first, second = [pool389.project(f, new[:, i]) for i, f in enumerate(models)]
        np.testing.assert_allclose(first, second, atol=1e-10)
        new[:, 1] = 0
        np.testing.assert_allclose(first, pool389.project(models[0], new[:, 0]))
        with self.assertRaises(ValueError):
            pool389.project(models[0], new[:2, 0])

    def test_invalid_training(self):
        for t in (np.ones((3, 2, 15, 8)), np.full((3, 2, 15, 8), np.nan), np.ones((3, 1, 15, 8))):
            with self.assertRaises(ValueError):
                pool389.fit(t)

    def test_complete_needs_both_scans(self):
        rows = [{v: dict(last=0.4, pair=0.42, r2=[0.7] * 7) for v in report389.VIEWS} for _ in range(10)]
        rows[0]["FLAIR"]["pair"] = 0.399
        rows[1]["T1"]["last"] = 0.3
        rows[2]["both"]["last"] = 0.1
        np.testing.assert_allclose(report389.summaries(rows, False)[0], [8, 0.7, 0.7])


class AggregatesTest(unittest.TestCase):
    def test_matched_draws(self):
        x = np.random.default_rng(3).normal(size=(6, 3, 1001, 4))
        out = aggregate389.middle(x)
        for i in (0, 1, 572, 1000):
            selected = np.stack([x[:, k, i] for k in aggregate389.RUNS[i]])
            np.testing.assert_array_equal(out[:, i], np.sort(selected, axis=0)[1])
        np.testing.assert_allclose(aggregate389.middle(x + 2) - out, 2.0)

    def test_rmse_resamples_studies_together(self):
        errors = np.array([[0.0, 2.0, 0.0], [0.0, 4.0, 2.0]])
        indices = np.array([[0, 0, 0], [2, 2, 1], [2, 1, 2]])
        out = precision389.rmse(errors, indices)
        np.testing.assert_allclose(out, [2.0, 0.0, np.sqrt(14 / 3), np.sqrt(14 / 3)])

    def test_bias_group_fields_only(self):
        with tempfile.TemporaryDirectory() as path:
            for arm in ("R1_side", "R1_average", "P1t_side"):
                for i in range(6):
                    np.savez(
                        Path(path) / f"bias_{arm}_{i}of6.npz",
                        names=["ST37SV"],
                        labels=["test"],
                        ways=["a tenth"],
                        held=272,
                        bias=0.2,
                        unrelated=[1, 2],
                    )
            stream = io.BytesIO()
            extract389.send_bias(Path(path), stream)
            stream.seek(0)
            with np.load(stream) as d:
                self.assertEqual(len(d.files), 18 * 5)
                self.assertEqual(
                    {x.split("_")[-1] for x in d.files}, {"names", "labels", "ways", "held", "bias"}
                )

    def test_aggregate_transfer_only(self):
        with tempfile.TemporaryDirectory() as path:
            for name in aggregate389.ARMS:
                kind, how = name.split("_")
                np.savez(
                    Path(path) / f"read_{name}.npz",
                    kind=kind,
                    how=how,
                    n=982,
                    held=272,
                    names=np.arange(253).astype(str),
                    r2=np.zeros((3, 253)),
                    boot=np.zeros((3, 1000, 253), dtype="f4"),
                    unrelated=[1, 2, 3],
                )
            stream = io.BytesIO()
            extract389.send(Path(path), stream)
            stream.seek(0)
            with np.load(stream) as d:
                self.assertFalse(any("unrelated" in field for field in d.files))
                scores, names = aggregate389.unpack(d)
                self.assertEqual(scores.shape, (6, 3, 1001, 253))
                self.assertEqual(len(names), 253)

    def test_equal_weight_per_family(self):
        import json

        data = json.loads((aggregate389.HERE.parent / "stage371/measures371.json").read_text())["measures"]
        groups = aggregate389.weights([r["name"] for r in reversed(data)])
        for k, w in groups.items():
            if k != "equal families":
                self.assertAlmostEqual(groups["equal families"][w > 0].sum(), 0.25)


class RecordedPanelsTest(unittest.TestCase):
    @unittest.skipUnless(
        all((aggregate389.HERE / f"bias_main{k}.npz").is_file() for k in (8, 10)),
        "requires the two completed simulations",
    )
    def test_first_and_last_study(self):
        # Check ordering after splitting work into batches. Only simulation data.
        import bias389

        score = bias389.score
        for panel in ("main8", "main10"):
            groups, (_, z, own, adj) = score.load(panel)
            with np.load(score.HERE / f"bias_{panel}.npz") as archive:
                for method, (test, train, _) in groups.items():
                    for arm in ("single", "join", "compress"):
                        inputs = score.build(test, train, arm, 9)
                        if arm == "join":
                            idx = pool389.trio(9)
                            # Independently scale and join the three runs.
                            scaled = [test[i] / np.sqrt(np.mean(np.var(train[i], axis=1))) for i in idx]
                            inputs = np.concatenate(scaled, axis=-1)
                        block = np.hstack(tuple(inputs))
                        got = bias389.estimate((block, z.astype(float), adj, own.astype(float), [100, 299]))
                        np.testing.assert_allclose(
                            archive[f"{method}_{arm}"][9, [0, -1]], got, atol=1e-9, rtol=0
                        )


if __name__ == "__main__":
    unittest.main()

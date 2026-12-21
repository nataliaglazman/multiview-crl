import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import paired_inputs as base
import score291 as s


class TestTransfer(unittest.TestCase):
    def test_pca_train_only(self):
        x = np.random.default_rng(1).normal(size=(2, 100, 8))
        y = base.components(x, 70, 5, True)
        x[:, 70:] *= 100
        np.testing.assert_allclose(base.components(x, 70, 5, True)[:, :70], y[:, :70])
        np.testing.assert_allclose(y[:, :70].std(1), 1)
        with self.assertRaises(ValueError):
            base.components(np.ones_like(x), 70, 5)

    def test_adjustment(self):
        rng = np.random.default_rng(2)
        cov = rng.normal(size=(150, 2))
        y = cov + 0.05 * rng.normal(size=cov.shape)
        self.assertGreater(s.metrics.pooled(*s.cross_fit(cov, y)), 0.95)
        self.assertLess(s.metrics.pooled(*s.cross_fit(cov, y, cov)), 0.1)

    def test_planted(self):
        rng = np.random.default_rng(10)
        train, n = 120, 250
        shared, r = rng.normal(size=(2, n, 2))
        a = rng.normal(size=(2, n, 2))
        codes = {}
        for arm in ("R", "A"):
            signal = np.stack([np.column_stack([shared, r if arm == "R" else a[v]]) for v in range(2)])
            for key in s.labels.LABS[arm]:
                codes[key] = signal + 0.08 * rng.normal(size=signal.shape)
        acq = np.arange(n - train), rng.normal(size=(n - train, 2))
        g = base.Targets(np.arange(n), ["test"], ["family"], r[:, :1])
        report = s.analyse(codes, [g], acq, train, width=4, draws=100)
        self.assertEqual(report["verdict"], "R higher")
        self.assertGreater(report["D"]["r2"], 0.4)
        self.assertGreater(report["features"][0]["scores"]["R_residual"], 0.8)
        json.dumps(report, allow_nan=False)
        flipped = {
            k: codes[v]
            for arm, other in (("R", "A"), ("A", "R"))
            for k, v in zip(s.labels.LABS[arm], s.labels.LABS[other])
        }
        parts, _ = s.decompose(flipped, train, width=4)
        counts = np.ones((10, n - train))
        stats = {k: [s.transfer(parts[k, "residual", i], counts) for i in range(3)] for k in ("R", "A")}
        self.assertEqual(s.rule(stats)["verdict"], "A higher")
        self.assertEqual(s.rule({"A": stats["R"], "R": stats["R"]})["verdict"], "similar")

    def test_rule_guards(self):
        def case(x, same=0.4):
            return {"S": np.full(5, same), "X": np.full(5, x)}

        for r in ([case(0.2, 0.03)] * 3, [case(0.5), case(0.5), case(0.05)]):
            self.assertEqual(s.rule(dict(R=r, A=[case(0.1)] * 3))["verdict"], "unresolved")

    def test_bank_mismatch(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            (root / "stage272").mkdir()
            (root / "stage272/score.json").write_text(json.dumps({"stops": s.labels.STOPS}))
            np.save(root / "train_ids.npy", np.arange(1121))
            ids = np.arange(1552).astype(str)
            paths, _ = s.labels.code_paths(root)
            for p in paths.values():
                p.parent.mkdir(exist_ok=True, parents=True)
                np.savez(p, ids_train=ids[:1121][::-1])
            steps = {f"Rstop_s{k}": v for k, v in s.labels.STOPS.items()}
            with patch("adni_anchors.representations", return_value=({}, (ids[:1121], ids[1121:]))), patch.object(
                s.labels, "export_steps", return_value=steps
            ), self.assertRaisesRegex(ValueError, "bank order"):
                base.load(SimpleNamespace(adni=root, bank2=root))

    def test_aggregate_guard(self):
        with TemporaryDirectory() as d:
            for features in ([], ["012_S_1234"] * 661, [float("nan")] * 661):
                with self.assertRaises(ValueError):
                    base.save(SimpleNamespace(out=Path(d)), {}, dict(features=features, verdict="test"))
                self.assertFalse((Path(d) / "score.json").exists())

    def test_full_inventory(self):
        groups = []
        reference = {"freesurfer": {}, "clinical": {}}
        for key, family, count in [("whole", "whole", 253), ("own", "own", 253), ("clinical", "clinical", 155)]:
            names = [str(i) for i in range(count)]
            groups.append(base.Targets(np.r_[0:710, 1121:1393], names, [family] * count, np.ones((982, count))))
            data = dict(features=[dict(family=family, name=k, n=982, held=272, in_rules=True) for k in names])
            if key == "clinical":
                reference["clinical"] = data
            else:
                reference["freesurfer"][key] = data
        base.check_groups(groups, reference, 1121)
        groups[2].names[0] = "changed"
        with self.assertRaisesRegex(ValueError, "inventory"):
            base.check_groups(groups, reference, 1121)

    def test_bootstrap_matches_expanded_rows(self):
        rng = np.random.default_rng(19)
        y, p = rng.normal(size=(2, 130, 20))
        draws = rng.integers(130, size=(100, 130))
        counts = np.stack([np.bincount(i, minlength=130) for i in draws])
        predicted = s.metrics.boot_pooled(y, p, counts)
        np.testing.assert_allclose(predicted, [s.metrics.pooled(y[i], p[i]) for i in draws], atol=1e-12)

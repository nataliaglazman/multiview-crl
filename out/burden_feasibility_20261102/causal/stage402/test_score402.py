"""Known-answer decisions plus an optional end-to-end test with artificial data."""

import csv
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import score402 as s
import recount402


def names():
    with (s.HERE / "size_reading.csv").open() as f:
        return [r["code"] for r in csv.DictReader(f)]


class Checks(unittest.TestCase):
    def test_size_weighting_and_decision(self):
        bins = s.groups(names())
        small = np.any([x[0] for x in bins.values()], axis=0)
        data = np.zeros((3, 3, 2, 1001, 253), dtype=np.float32)
        data[1, :, :, :, small] = 0.02
        data[0, :, :, :, small] = 0.05
        report = s.summarize(data, bins, True)
        self.assertTrue(report["preferential"])
        self.assertAlmostEqual(report["comparisons"]["detail-plain"]["small"][0], 0.03)
        data[1, :, :, :, ~small] = 0.02
        self.assertFalse(s.summarize(data, bins, True)["credit_added_task"])
        self.assertNotIn("credit_added_task", s.summarize(data, bins, False))

    def test_common_draws(self):
        r = np.random.default_rng(71).normal(size=(3, 1001, 2))
        np.testing.assert_allclose(s.paired_median(r + 0.03) - s.paired_median(r), 0.03, atol=1e-10)

    def test_fold_gate(self):
        m = s.groups(names())
        v = np.zeros((3, 3, 2, 1001, 253))
        v[0, :, 0, :, :] = 0.2
        self.assertFalse(s.summarize(v, m, True)["comparisons"]["detail-auto"]["lead"])


def trial(root):
    import both304 as reader

    rng = np.random.default_rng(402)
    n, q = 1552, 512
    codes = rng.normal(size=(2, n, q)).astype("f")
    ids = np.array([f"fake{i}" for i in range(n)])
    rows = np.r_[np.arange(710), np.arange(1121, 1393)]
    measures = rng.permutation(names()).tolist()
    y = codes[0, rows, :253] + codes[1, rows, :253]

    def table(kind, ids, a):
        return measures, rows, y if kind == "whole" else y + 0.1, None, 181

    checks = {"plain": [], "auto": []}
    for seed in s.SEEDS:
        baseline = root / "runs" / s.PLAIN.format(seed)
        new = root / "stage402" / f"local402_s{seed}"
        for path in (baseline, new):
            path.mkdir(parents=True)
            history = [
                dict(step=i, heldout={"heldout_loss": 2}, loss={"global": 0.1, "detail402": 2.1})
                for i in range(0, 20001, 2000)
            ]
            args = {
                k: "test"
                for k in (
                    "bank",
                    "seed",
                    "content_units",
                    "steps",
                    "code_batches",
                    "code_neighbours",
                    "cut_residual",
                    "fifth_conv",
                    "jitter",
                    "rotate",
                    "backbone",
                    "t1key",
                )
            }
            (path / "report.json").write_text(
                json.dumps(dict(args=args, history=history, detail402={"weight": 4, "draws": 64}))
            )
        (new.parent / f"train_s{seed}.log").write_text("step    50 global 2.323 detail402 5.122 0.61s/step\n")
        for method, file in (
            ("plain", root / "stage276/exports" / (s.PLAIN.format(seed) + "_step20k.npz")),
            ("auto", root / "stage344/exports" / (s.AUTO.format(seed) + "_step20000.npz")),
            ("detail", root / "stage402/exports" / f"local402_s{seed}.npz"),
        ):
            file.parent.mkdir(parents=True, exist_ok=True)
            fields = {}
            for key, indices in zip(("train", "val", "test"), np.split(np.arange(n), [1121, 1396])):
                fields["ids_" + key] = ids[indices]
                fields["code_" + key] = codes[:, indices]
            np.savez(file, meta=json.dumps(dict(step=20000)), **fields)
            if method in checks:
                checks[method].append(hashlib.sha256(file.read_bytes()).hexdigest()[:12])

    def ref(adni, labels, values):
        parts = adni / "stage371/parts"
        parts.mkdir(parents=True)
        for key, part in [(1, "R1e"), (2, "P1e")]:
            for v, view in enumerate(s.VIEWS):
                for i, cols in enumerate(np.array_split(np.arange(253)[::-1], 18)):
                    np.savez(
                        parts / f"bias_{part}_{view}_{i}.npz",
                        names=np.array(labels)[cols],
                        unread=1 - values[key, :, v][:, :1, cols],
                    )
        return compare(adni, labels, values)

    compare = s.reference_gap
    with patch.object(s, "CHECKS", checks), patch.object(reader, "table", table), patch.object(
        s, "reference_gap", ref
    ), patch.object(sys, "argv", ["score402", str(root)]):
        s.main()
    out = root / "stage402"
    results = json.loads((out / "result.json").read_text())
    assert results["passed"] and not results["whole"]["credit_added_task"]
    assert results["whole"]["comparisons"]["detail-auto"]["small"] == [0, 0, 0]
    print(recount402.recount(out, s.HERE / "size_reading.csv"))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        trial(Path(folder))

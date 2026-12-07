"""Tests for stage 123's ae_bank.py: its start is the floor the scoring tools rebuild, and its run reads like warm.py's.
Needs the PC's synthetic main bank (only its file names and interior cells; no training).

cd /home/ng24/projects/multiview-crl && PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. \
    /home/ng24/miniconda3/envs/monai_env/bin/python -m unittest discover -s out/burden_feasibility_20261102/causal/stage123 -p 'test_ae_bank.py'
"""

import argparse
import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
EXPERIMENT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import ae_bank as AE  # noqa: E402
import code_audit  # noqa: E402

BANK = str(EXPERIMENT / "bank_causal_nofield_fixedpos")


def same(a, b):
    return sorted(a) == sorted(b) and all(torch.equal(a[k].cpu(), b[k].cpu()) for k in a)


class Floor(unittest.TestCase):
    def test_start_is_the_floor(self):
        _, model, pool = AE.build(BANK, 8, 6)
        _, model2, pool2 = AE.build(BANK, 8, 6)
        self.assertTrue(same(model.state_dict(), model2.state_dict()))
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "run"
            run.mkdir()
            a = argparse.Namespace(bank=BANK, run=run, steps=20000, every=2000, t1key="t1_04", content_units=8, seed=6)
            (run / "report.json").write_text(json.dumps({"args": AE.run_args_record(a), "history": []}))
            report, floor, floor_pool, residual, step = code_audit.load_run(run, torch.device("cpu"), trained=False)
        self.assertTrue(residual)
        self.assertEqual(step, 0)
        self.assertTrue(same(model.state_dict(), floor.state_dict()))
        self.assertTrue(same(pool.state_dict(), floor_pool.state_dict()))
        self.assertEqual(floor_pool.units, 8)
        _, other, _ = AE.build(BANK, 8, 7)
        self.assertFalse(same(model.state_dict(), other.state_dict()))

    def test_code_is_the_first_units(self):
        _, model, pool = AE.build(BANK, 10, 66)
        decoders = torch.nn.ModuleList([AE.Decoder(10) for _ in range(2)])
        x = torch.randn(4, 2, 64, 64, 64)
        x[:, :, :8] = 0  # some background, as in the bank
        losses = AE.reconstruction(model, pool, decoders, x, 10)
        self.assertEqual(len(losses), 2)
        self.assertTrue(all(torch.isfinite(v) for v in losses))
        self.assertEqual(tuple(decoders[0](torch.zeros(3, 10)).shape), (3, 1, 64, 64, 64))

    def test_weighted_loss(self):
        target = torch.zeros(2, 1, 4, 4, 4)
        target[:, :, :2] = 1.0
        self.assertAlmostEqual(float(AE.weighted(target.clone(), target)), 0.0)
        # an error of 1 everywhere: the weights cancel within each subject
        self.assertAlmostEqual(float(AE.weighted(target + 1, target)), 1.0, places=6)


if __name__ == "__main__":
    unittest.main()

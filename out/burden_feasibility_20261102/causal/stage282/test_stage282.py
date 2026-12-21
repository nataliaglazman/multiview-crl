"""Freeze semantics, strict report checks, growth rules and exact trainer generation."""
import copy
import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

import freeze282 as freeze
import make_warm282
import score282 as score
import reserve282


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(1, 2, 4, 2, 1), nn.GELU(),
            nn.Conv3d(2, 3, 4, 2, 1), nn.GELU(),
            nn.Conv3d(3, 4, 4, 2, 1), nn.GELU(),
            nn.Conv3d(4, 4, 4, 2, 1), nn.GELU(),
            nn.Flatten(), nn.Linear(4, 8),
        )


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder, self.encoder_v1 = Encoder(), Encoder()
        self.unused = nn.Linear(8, 8)


class FreezeTest(unittest.TestCase):
    def test_all_arms_adamw_and_backward(self):
        torch.manual_seed(280)
        initial = Model()
        x = torch.randn(3, 1, 16, 16, 16)
        for arm in score.ARMS:
            model = copy.deepcopy(initial)
            freeze.configure(model, arm)
            before = freeze.snapshot(model)
            trainable = [p for p in model.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(trainable, lr=.01)
            # Gradients must pass through the frozen linear map to the convolutional layers.
            opt.zero_grad(set_to_none=True)
            (model.encoder.net(x).square().sum() + model.encoder_v1.net(x).square().sum()).backward()
            opt.step()
            audit = freeze.audit(model, before, arm, True)
            for group, stats in audit.items():
                self.assertEqual(stats["trainable"], score.active(arm, group))
                self.assertEqual(stats["unchanged"], not score.active(arm, group))

    def test_changed_frozen_param_refused(self):
        model = Model()
        freeze.configure(model, "H")
        before = freeze.snapshot(model)
        with torch.no_grad():
            model.encoder.net[0].bias.add_(1)
        with self.assertRaises(RuntimeError):
            freeze.audit(model, before, "H", False)

    def test_no_trainable_change_refused(self):
        model = Model()
        freeze.configure(model, "C")
        with self.assertRaises(RuntimeError):
            freeze.audit(model, freeze.snapshot(model), "C", True)

    def test_copy(self):
        self.assertEqual(make_warm282.render(), (Path(__file__).parent / "warm.py").read_text())


class RuleTest(unittest.TestCase):
    def test_reserve_without_overwriting_other_stages(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "out/burden_feasibility_20261102"
            other = d / "causal/stage280"
            other.mkdir(parents=True)
            (other / "NOTES.md").write_text("other experiment")
            h = d / "HANDOFF.md"
            c = d / "STAGES_CLAIMED.md"
            h.write_text("next free number is 282)\n| stage | question | verdict | item |\n|---|---|---|---|\n")
            c.write_text("# Claims\n- 281 is another experiment\n- 280 is another experiment\n")
            with contextlib.redirect_stdout(io.StringIO()):
                reserve282.reserve(tmp)
            self.assertIn("next free number is 283", h.read_text())
            self.assertIn("- 282 is Codex", c.read_text())
            self.assertIn("- 281 is another experiment", c.read_text())
            self.assertEqual((other / "NOTES.md").read_text(), "other experiment")
            self.assertTrue((d / "causal/stage282").is_dir())
            with self.assertRaises(SystemExit):
                reserve282.reserve(tmp)

    def test_classifications(self):
        for f, h, c, words in [
            (True, True, True, "Either group"), (True, True, False, "readout alone"),
            (True, False, True, "convolutions alone"), (True, False, False, "Joint adaptation"),
            (False, True, True, "Inconclusive"),
        ]:
            self.assertIn(words, score.conclusion({arm: {"acquires": v}
                                                  for arm, v in zip(("F", "H", "C"), (f, h, c))}))

    def test_growth_paired(self):
        def mem(vals):
            return {str(s): {"own": {"drop": v}} for s, v in zip(score.SEEDS, vals)}
        m = {"R6k": mem([.1, .05, .2]), "H20k": mem([.2, .14, .2]),
             "C20k": mem([.17, .20, .21])}
        self.assertTrue(score.growth(m, "H20k")["acquires"])
        self.assertFalse(score.growth(m, "C20k")["acquires"])
        self.assertAlmostEqual(score.growth(m, "H20k")["median"], .09)

    def test_audit_gate(self):
        row = {f"{view}_{group}": {"count": n, "trainable": group == "head",
               "unchanged": group == "conv", "max_abs_change": 0.0 if group == "conv" else .001}
               for view in ("T1", "FLAIR") for group, n in score.COUNTS.items()}
        score.verify_audit(row, "H")
        row["T1_conv"]["max_abs_change"] = .001
        with self.assertRaises(ValueError):
            score.verify_audit(row, "H")

    def test_full_report_panel(self):
        with tempfile.TemporaryDirectory() as tmp:
            adni = Path(tmp)
            (adni / "stage282").mkdir()
            for seed in score.SEEDS:
                parent = adni / "runs" / score.BASE.format(seed)
                parent.mkdir(parents=True)
                source = parent / "model_06000.pt"
                source.write_bytes(f"source {seed}".encode())
                sha = hashlib.sha256(source.read_bytes()).hexdigest()
                for arm in score.ARMS:
                    def audit(start):
                        return {
                            f"{view}_{kind}": {
                                "count": n,
                                "trainable": score.active(arm, f"{view}_{kind}"),
                                "unchanged": start or not score.active(arm, f"{view}_{kind}"),
                                "max_abs_change": 0.0 if start or not score.active(arm, f"{view}_{kind}") else .001,
                            } for view in ("T1", "FLAIR") for kind, n in score.COUNTS.items()
                        }
                    (adni / "stage282" / f"DONE_{arm}_s{seed}").touch()
                    dest = adni / "runs" / f"stage282_{arm}_s{seed}"
                    dest.mkdir()
                    report = {"branch": {
                        "arm": arm, "seed": seed, "start_step": 6000,
                        "source_sha256": sha, "fresh_optimizer": True, "start_groups": audit(True),
                    }, "history": [
                        {"step": step, "branch_audit": audit(step == 6000),
                         "loss": {"global": .01}, "heldout": {"heldout_loss": .05}}
                        for step in range(6000, 20001, 2000)
                    ]}
                    (dest / "report.json").write_text(json.dumps(report))
            self.assertEqual(len(score.verify_reports(adni)), 9)
            report["branch"]["source_sha256"] = "different"
            (dest / "report.json").write_text(json.dumps(report))
            with self.assertRaises(ValueError):
                score.verify_reports(adni)

    def test_complete_rule_summary_and_reference_gate(self):
        import score274 as reader
        old = {k: getattr(reader, k) for k in
               ("MEMORISED", "TEST_ONLY", "AGREEING", "ANATOMY", "CROSS", "CELLS", "DIFFS")}
        try:
            score.configure_reader(reader)
            def block(vals):
                return {str(s): {
                    **{part: {"train": .5, "new": .5 - d, "drop": d} for part in ("own", "shared", "whole")},
                    "memorised_share": d / .5,
                } for s, d in zip(score.SEEDS, vals)}
            def interval(point):
                return {"point": point, "lo": point - .001, "hi": point + .001}
            mem = {side: block(score.REF_DROPS.get(side, (.23, .25, .26))) for side in score.SIDES}
            mem["C20k"] = block((.11, .12, .13))
            mem["ae512"] = block((.0, .01, .0))
            anatomy = {table: {
                "M": {side: {"heldout": interval(score.REF_M.get(side, (.28, .23))[i])}
                      for side in score.SIDES},
                "diffs": {f"{x}-{y}": {"heldout": interval(0)} for x, y in reader.DIFFS},
            } for i, table in enumerate(("whole", "own"))}
            cells = {f"{x}-{y}": {
                "C": {"kernel": {"a": {"median": .97}}},
                "A": {"kernel": {"a": {"median": score.REF_A}}},
                "D": interval(.0045),
            } for x, y in reader.CELLS}
            result = {"memorisation": mem, "memorisation_test": {"R6k": mem["R6k"]},
                      "anatomy": anatomy, "agreement": {"cells": cells, "participation": {"R6k_s42": [30, 31]}},
                      "reports": {"H42": {"loss": {"20000": .01}, "val_loss": {"20000": .1}}}}
            with tempfile.TemporaryDirectory() as tmp:
                args = SimpleNamespace(score=Path(tmp) / "score.json", summary=Path(tmp) / "rules.txt")
                args.score.write_text(json.dumps(result))
                import contextlib
                import io
                with contextlib.redirect_stdout(io.StringIO()):
                    score.rules(args)
                self.assertIn("readout alone", args.summary.read_text())
                result["agreement"]["cells"]["R6k-R20k"]["A"]["kernel"]["a"]["median"] = .7
                args.score.write_text(json.dumps(result))
                with self.assertRaises(SystemExit):
                    score.rules(args)
        finally:
            for k, v in old.items():
                setattr(reader, k, v)

    def test_exports_step_and_order(self):
        splits = {"train": 3, "val": 2, "test": 1}
        old = score.SPLITS
        score.SPLITS = splits
        try:
            with tempfile.TemporaryDirectory() as tmp:
                files = {}
                arrays = {f"code_{s}": np.ones((2, n, 512)) for s, n in splits.items()}
                arrays.update({f"ids_{s}": np.array([f"{s}{i}" for i in range(n)]) for s, n in splits.items()})
                for side in ("R6k", "H20k"):
                    path = Path(tmp) / f"{side}.npz"
                    step = int(side[1:-1]) * 1000
                    np.savez(path, **arrays, meta=f'{{"step": {step}, "units": 512}}')
                    files[f"{side}_s42"] = path
                score.validate_exports(files)
                np.savez(files["H20k_s42"], **arrays, meta='{"step": 10000, "units": 512}')
                with self.assertRaises(ValueError):
                    score.validate_exports(files)
                arrays["ids_train"] = arrays["ids_train"][::-1]
                np.savez(files["H20k_s42"], **arrays, meta='{"step": 20000, "units": 512}')
                with self.assertRaises(ValueError):
                    score.validate_exports(files)
        finally:
            score.SPLITS = old


if __name__ == "__main__":
    unittest.main()

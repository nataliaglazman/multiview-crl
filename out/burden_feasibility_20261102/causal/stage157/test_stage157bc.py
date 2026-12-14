"""Stage 157 steps 2 and 3's small pieces: smoke_read.py's rule and estimates, and the job scripts' syntax.

cd /home/ng24/projects/multiview-crl && /home/ng24/miniconda3/envs/monai_env/bin/python -m unittest \
    out/burden_feasibility_20261102/causal/stage157/test_stage157bc.py
"""

import subprocess
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import smoke_read as R  # noqa: E402

LOG = """step     1 code neighbourhoods rebuilt, spread None
step    50 global 3.100 predict 0.900 12.40s/step
step   100 global 3.000 predict 0.880 11.20s/step
STOPPED at step 100
resumed from step 100
step   150 global 2.900 predict 0.870 10.10s/step
step   200 global 2.800 predict 0.860 10.00s/step
DONE
"""
PARTS = [{"wall_s": 2000.0, "card": "A100", "total_gib": 40.0, "peak_reserved_gib": 30.0, "peak_allocated_gib": 28.0},
         {"wall_s": 1500.0, "card": "A100", "total_gib": 40.0, "peak_reserved_gib": 30.5, "peak_allocated_gib": 28.0}]


def csv(*used, total=40960):
    return "".join(f"2026/12/08 12:00:{i:02d}.000, {u}, {total}\n" for i, u in enumerate(used))


class SmokeRead(unittest.TestCase):
    def test_rates_by_part(self):
        r = R.rates(LOG)
        self.assertEqual(r[(1, 100)], 11.2)
        self.assertEqual(r[(2, 200)], 10.0)
        self.assertNotIn((1, 200), r)

    def test_estimates(self):
        out = R.read(LOG, PARTS, csv(1000, 30000, 31000), 600, 2**30)
        d = out["described"]
        self.assertEqual(d["seconds_per_step"], 10.0)
        self.assertAlmostEqual(d["rebuild_s"], 120.0)
        self.assertAlmostEqual(d["evaluation_s"], 380.0)
        hours = (20000 * 10 + 40 * 120 + 11 * 380 + 600) / 3600
        self.assertAlmostEqual(d["projected_hours_per_seed"], round(hours, 1))
        self.assertEqual(out["gpu_samples"], 3)

    def test_the_rule(self):
        self.assertTrue(R.read(LOG, PARTS, csv(36864), 0, 0)["rule"].startswith("passes"))  # exactly 90%
        self.assertTrue(R.read(LOG, PARTS, csv(36865), 0, 0)["rule"].startswith("stop"))
        torch_only = R.read(LOG, PARTS, "", 0, 0)
        self.assertIn("torch", torch_only["peak_source"])
        self.assertAlmostEqual(torch_only["peak_gib"], 30.5)
        self.assertTrue(torch_only["rule"].startswith("passes"))

    def test_a_short_log_is_refused(self):
        with self.assertRaises(ValueError):
            R.read(LOG.split("resumed")[0], PARTS, csv(1), 0, 0)


class Scripts(unittest.TestCase):
    def test_bash_syntax(self):
        for name in sorted(HERE.glob("*_s157[bc].sh")):
            done = subprocess.run(["bash", "-n", str(name)], capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, f"{name.name}: {done.stderr}")


if __name__ == "__main__":
    unittest.main()

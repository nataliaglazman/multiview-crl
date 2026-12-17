"""Stage 248 amendment A1's check (NOTES.md): the stand-in run's recomputed gauge on the GPU with cuDNN TF32 on and off,
and the stand-in export's, against the CPU's. Output in tf32_check.txt.

  python tf32_check.py TEST_WORKDIR   (test_overlap248.py's work folder; PYTHONPATH as for the test)
"""

import sys
from pathlib import Path
import numpy as np, torch
import warm, code_audit, overlap248 as O
work = Path(sys.argv[1]); run = work / "runs" / "standin_codebatch_c20_s42"
torch.set_num_threads(6)
_, model, pool, residual, step = code_audit.load_run(run, "cpu")
train = warm.Bank(str(work / "bank"), "train", "t1_04", None, residual, real=True)
cpu = O.gauge_statistics(warm.recalibrated_pool(model, pool, train, "cpu"))
eps = pool.gauges[0].eps
def compare(name, other):
    m = np.max(np.abs(other[0] - cpu[0]) / np.sqrt(cpu[1] + eps)); v = np.max(np.abs((other[1] + eps) / (cpu[1] + eps) - 1))
    print(f"{name}: mean {m:.2g} SD, variance ratio {v:.2g}")
for tf32 in (True, False):
    torch.backends.cudnn.allow_tf32 = tf32
    _, gm, gp, _, _ = code_audit.load_run(run, "cuda")
    compare(f"cuda, cudnn TF32 {'on' if tf32 else 'off'}", O.gauge_statistics(warm.recalibrated_pool(gm, gp, train, "cuda")))
with np.load(work / "exports" / f"{run.name}.npz") as d:
    compare("the test's export (cuda, defaults)", [d["gauge_recomputed_mean"], d["gauge_recomputed_var"]])

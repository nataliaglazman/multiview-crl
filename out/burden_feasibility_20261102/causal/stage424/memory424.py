"""Stage 424: will batch 256 fit a 32 GB card? The trainer itself on made-up scans of 48 and 64 voxels a side (its own evaluation of 32 people does not fit this card's share at 96), several batches,
under a 1.7 GB cap; the peak grows by the same amount per person and per voxel, which the two sizes check, so the need at 96 voxels a side is read off.   python memory424.py WORK [ae]      (run alone; ae: the autoencoder's settings)"""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
D = ROOT / "out/burden_feasibility_20261102"
CODE = Path("/data/natalia/stage424_trial/m/checkout")
work, ae = Path(sys.argv[1]), "ae" in sys.argv[2:]
wrap = """import atexit, os, runpy, sys, torch
torch.cuda.set_per_process_memory_fraction(1.7 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
n = [0]
def look(o, a, k):
    n[0] += 1
    if n[0] == 4: print('PEAK', torch.cuda.max_memory_allocated() / 2**20, torch.cuda.max_memory_reserved() / 2**20, flush=True); os._exit(0)
    torch.cuda.reset_peak_memory_stats()
import importlib; importlib.import_module("torch.optim.optimizer").register_optimizer_step_post_hook(look)
sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')"""
(work / "look.py").write_text(wrap)
C = CODE / "out/burden_feasibility_20261102"
env = dict(os.environ, PYTHONPATH=":".join(map(str, (C / "stage404", C / "stage333", C / "stage305", C / "stage90", C, CODE / "out/regional_pilot_20261028/shim", CODE))), PYTHONDONTWRITEBYTECODE="1", PYTHONWARNINGS="ignore")
edges, slopes = (48, 64), {}
for edge in edges:
  bank = work / f"bank{edge}"
  if not bank.exists():
      bank.mkdir(parents=True)
      r = np.random.default_rng(0)
      n0 = 0
      for split, n in (("train", 100), ("val", 34), ("test", 34)):
          for v in ("t1", "flair"):
              np.save(bank / f"{split}_{v}.npy", r.standard_normal((n, edge, edge, edge), dtype=np.float32).astype(np.float16))
          np.save(bank / f"{split}_ids.npy", np.array([f"made{n0 + i:04d}" for i in range(n)]))
          n0 += n
      (bank / "bank_meta.json").write_text("{}")
  peaks = {}
  for b in ((32, 64, 96) if edge == 48 else (8, 16, 32)):
      more = ["--uniform", "--lr", "3e-4", "--recon-only"] if ae else ["--uniform"]
      run = work / f"mem_{'ae' if ae else 'con'}_{edge}_{b}_j1p5_"
      cmd = [sys.executable, str(work / "look.py"), str(C / "stage404/whole404.py"), "train", str(bank), str(run), "cold", "100", "100", *"--pool tail --t1key t1 --real --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 512 --backbone ae --cut-residual --seed 42 --jitter 1.5".split(), *more, "--batch-size", str(b)]
      got = subprocess.run(cmd, cwd=CODE, env=env, capture_output=True, text=True)
      line = [x for x in got.stdout.splitlines() if x.startswith("PEAK")]
      print(f"{edge} voxels a side, batch {b}:", line or (got.stdout[-300:], got.stderr[-600:]), flush=True)
      if line:
          peaks[b] = float(line[0].split()[1])
  slopes[edge], at = np.polyfit(list(peaks), list(peaks.values()), 1)
  print(f"{edge}: {slopes[edge]:.2f} MiB a person, {slopes[edge] / edge**3 * 1e6:.1f} MiB a person and million voxels; the rest {at:.0f} MiB, of it scans {2 * 100 * edge**3 * 2 / 2**20:.0f}")
each = max(v / k**3 for k, v in slopes.items()) * 96**3
scans = 2 * 1121 * 96**3 * 2 / 2**20
print(f"at 96: about {each:.0f} MiB a person; the scans {scans / 1024:.1f} GB;", "; ".join(f"batch {b}: about {(each * b + scans) / 1024 + 0.8:.1f} GB" for b in (32, 64, 128, 256)), "(0.8 GB added for weights and the driver)")

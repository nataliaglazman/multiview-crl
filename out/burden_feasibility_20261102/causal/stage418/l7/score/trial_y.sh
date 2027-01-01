#!/bin/bash
# score7.py's job on the made-up people of ../../after/trial_u.sh, round 1 ended there; the networks with labels are made up.   bash trial_y.sh
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd) W=/data/natalia/stage418_trial D=out/burden_feasibility_20261102 PY=/home/ng24/miniconda3/envs/monai_env/bin/python
echo 600 > /proc/self/oom_score_adj; ulimit -c 0; cd "$W/checkout" || exit 1
mkdir -p $D/stage418p7s; cp "$S"/{RULES_L7.md,*.py,groups419.json,job_score7.sh} $D/stage418p7s/
export PATH=$W/bin:$PATH OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONWARNINGS=ignore S409_TRAIN=250 S409_PROCS=4 S418_SAVED=2
"$PY" - "$D" <<'END' || exit 1
import hashlib, sys
from pathlib import Path
import numpy as np, torch
D = Path(sys.argv[1]); A = D / "adni"; sha = lambda b: hashlib.sha256(b).hexdigest()[:12]; O = A / "stage418p7"; (O / "exports").mkdir(parents=True, exist_ok=True)
with np.load(A / "stage384/local/people.npz") as d: y, held, rows, n = d["y"].astype(float), d["held"], d["rows"], int(d["n_train"])
at = np.flatnonzero(~held); aside = np.sort(np.random.default_rng(1).permutation(at)[: len(at) // 10]); fit = np.setdiff1d(at, aside); mean, sd = y[fit].mean(0), y[fit].std(0)
np.savez(O / "labels7.npz", mean=mean, sd=sd, fit=fit, aside=aside)
rng = np.random.default_rng(5)
with np.load(A / "stage418p/exports/adni_n4_96_codebatch_predict0_aimlocal418_small256w0_c512_20k_j1p5_aeenc_scanonly_s42_step20000.npz") as d: base = {k: d[k] for k in d.files}
for tag in ("nomatch", "match"):
    for step in (1250, 20000):
        run = f"adni_n4_96_codebatch_predict0_labels418_{tag}_c512_20k_j1p5_aeenc_scanonly_s42"; (A / "runs" / run).mkdir(exist_ok=True)
        np.savez(O / "exports" / f"{run}_step{step:05d}.npz", **{k: v + (rng.normal(0, v.std(), v.shape).astype(np.float32) if step == 20000 else 0) if k.startswith("code") else v for k, v in base.items()})
        state = {}
        for v in range(2):
            x = np.concatenate([base[f"code_{s}"][v] for s in ("train", "val", "test")]).astype(float); x = (x - x[:n].mean(0)) / x[:n].std(0, ddof=1); z = (y - mean) / sd; f = rows[fit]
            w = np.linalg.solve(x[f].T @ x[f] + 300 * np.eye(512), x[f].T @ z[fit]); state |= {f"say.{v}.weight": torch.tensor(w.T, dtype=torch.float32), f"say.{v}.bias": torch.zeros(253)}
        torch.save({"small": state}, A / "runs" / run / f"model_{step:05d}.pt")
job = D / "stage418p7s/job_score7.sh"; lines = job.read_text().splitlines()
for i, x in enumerate(lines):
    if x.startswith("check $") or x.startswith("check eval"):
        _, path, old = x.split(); real = Path(path.replace("$A", str(A)).replace("$D", str(D)))
        if not real.exists(): lines[i] = ""; continue
        if "/adni/" in str(real) or real.name in ("all371.py", "bias304.py"): lines[i] = f"check {path} {sha(real.read_bytes())}"
        else: assert sha(real.read_bytes()) == old, (path, "is not the cluster's")
job.write_text("\n".join(lines).replace("--jobs 16", "--jobs 5") + "\n")
END
(cd "$D/stage418p7s" && sha256sum RULES_L7.md *.py groups419.json job_score7.sh > frozen_p7s.sha256)
bash "$D/stage418p7s/job_score7.sh"

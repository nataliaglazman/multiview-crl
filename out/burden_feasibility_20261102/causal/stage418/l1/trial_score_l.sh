#!/bin/bash
# Attempt L's scoring job on the made-up people of trial418l.sh, whose job has ended there, with made-up codes in place of the networks'.   bash trial_score_l.sh WORK
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd) W=$1 D=out/burden_feasibility_20261102 PY=/home/ng24/miniconda3/envs/monai_env/bin/python
echo 600 > /proc/self/oom_score_adj; ulimit -c 0
R=$W/checkout/$D; [ ! -e "$R/stage418q" ] && [ ! -e "$R/adni/stage418q" ] || { echo "it is there already"; exit 1; }
mkdir -p "$R/stage418q" "$R/adni/stage418p"/{exports,curves} "$R/adni/runs"
cp "$S"/{RULES_L.md,score418p.py,local418.py,real_k418.py,levels_real418.py,levels418.py,one418.py,look418.py,predict418.py,groups419.json,job_score418p.sh} "$R/stage418q/"
cd "$W/checkout" || exit 1
export PATH=$W/bin:$PATH OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore S409_TRAIN=250 S409_PROCS=4
PYTHONPATH=out/regional_pilot_20261028/shim:. "$PY" - "$D" <<'END2' || exit 1
import hashlib, json, sys
import torch
from torch.nn import functional as F
import numpy as np
from pathlib import Path
D = Path(sys.argv[1]); A = D / "adni"; f = "adni_n4_96_codebatch_predict0_{}c512_20k_j1p5_aeenc_scanonly_s{}_step{:05d}.npz"; rng = np.random.default_rng(0)
torch.manual_seed(0); targets = None
for arm, tag in ((1, "aimlocal418_small256w4_"), (2, "aimlocal418_small256w0_")):
    for s in (42,) if arm == 1 else (42, 1, 2):
        with np.load(A / "stage333/exports" / f.format("", s, 20000)) as d:
            for step in (1250, 2500, 10000, 20000):
                new = {k: d[k] + (rng.normal(0, d[k].std() * 2000 / step, d[k].shape).astype(np.float32) if k.startswith("code") else 0) if k.startswith("code") else d[k] for k in d.files}
                np.savez(A / "stage418p/exports" / f.format(tag, s, step), **new)
                n = new["code_train"].shape[1], new["code_val"].shape[1], new["code_test"].shape[1]
                if targets is None:
                    targets = rng.normal(size=(sum(n), 256)).astype(np.float32); np.savez(A / "stage418p/targets_local.npz", train=targets[:n[0]], rest=targets[n[0]:])
                run = A / "runs" / f.format(tag, s, step).rsplit("_step", 1)[0]; run.mkdir(exist_ok=True)
                torch.save({"small": {f"say.{v}.{k}": .001 * torch.randn(*x) for v in (0, 1) for k, x in (("weight", (128, 512)), ("bias", (128,)))}}, run / f"model_{step:05d}.pt")
                z, each = torch.as_tensor(np.stack([new["code_val"][v] for v in (0, 1)])), []
                for i in range(0, n[1] - 31, 32):
                    q = [(x - x.mean(0)) / (x.std(0) + 1e-6) for x in z[:, i:i + 32]]; sim = F.normalize(q[0], dim=-1) @ F.normalize(q[1], dim=-1).T / .1; to = torch.arange(32)
                    each.append(float(F.cross_entropy(sim, to) + F.cross_entropy(sim.T, to)))
                report = run / "report.json"; old = json.loads(report.read_text()) if report.exists() else {"args": {"tau": "None"}, "history": []}
                old["history"].append({"step": step, "heldout": {"subjects": n[1], "heldout_loss": float(np.mean(each))}}); report.write_text(json.dumps(old))
            for b, tag2 in (("stage333", ""), ("stage415", "small256w4_")):
                early = A / b / "exports" / f.format(tag2, s, {42: 14000, 1: 12000, 2: 6000}[s])
                if not early.exists(): early.write_bytes((A / b / "exports" / f.format(tag2, s, 20000)).read_bytes())
        row = [{"step": t, "matched": .9, "heldout_loss": 1.0} for t in range(0, 20001, 2000)]
        (A / f"stage418p/curves/{arm}{s}.json").write_text(json.dumps({"curve": row, "partner": row, "small matches, aim T1, aim FLAIR": [[1, 1, 1], [0, .5, .5]]}))
sha = lambda b: hashlib.sha256(b).hexdigest()[:12]
job = D / "stage418q/job_score418p.sh"; lines = job.read_text().splitlines()
for i, x in enumerate(lines):
    if x.startswith("check $") or x.startswith("check eval"):
        _, path, old = x.split(); real = Path(path.replace("$A", str(A)).replace("$D", str(D)))
        if not real.exists(): lines[i] = ""; continue
        if "/adni/" in str(real) or real.name in ("all371.py", "bias304.py"): lines[i] = f"check {path} {sha(real.read_bytes())}"
        else: assert sha(real.read_bytes()) == old, (path, "is not the cluster's")
job.write_text("\n".join(lines).replace("--jobs 14", "--jobs 4").replace("--jobs 16", "--jobs 4").replace("step 12", "step 4") + "\n")
END2
(cd "$D/stage418q" && sha256sum RULES_L.md *.py groups419.json job_score418p.sh > frozen_q.sha256)
bash "$D/stage418q/job_score418p.sh"

#!/bin/bash
# The job of RULES_U.md on the made-up people of trial_score_l.sh, trial418s2.sh, trial_t.sh and trial_graph.sh, whose jobs have ended there.   bash trial_u.sh
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd) W=/data/natalia/stage418_trial D=out/burden_feasibility_20261102 PY=/home/ng24/miniconda3/envs/monai_env/bin/python
echo 600 > /proc/self/oom_score_adj; ulimit -c 0; cd "$W/checkout" || exit 1
mkdir -p $D/stage418u; cp "$S"/{RULES_U.md,*.py,groups419.json,kept245.json,job_after418.sh} $D/stage418u/
export PATH=$W/bin:$PATH OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONWARNINGS=ignore S409_TRAIN=250 S409_PROCS=4 S418_EDGE=24 S418_ANY=1
"$PY" - "$D" $([ "${1:-1}" = 1 ] || echo more) <<'END' || exit 1
import hashlib, json, sys
from pathlib import Path
import numpy as np, torch
from torch import nn
D = Path(sys.argv[1]); A = D / "adni"; sha = lambda b: hashlib.sha256(b).hexdigest()[:12]
name = "adni_n4_96_codebatch_predict0_{}c512_20k_j1p5_aeenc_scanonly_s{}_step20000"
scans = [np.concatenate([np.load(A / f"bank_n4_96/{s}_{v}.npy") for s in ("train", "val", "test")]).astype(np.float32) for v in ("t1", "flair")]
torch.manual_seed(1)
for folder, tag in (("stage418p", "aimlocal418_small256w0_"), ("stage333", "")):   # a network whose code is the saved made-up code
    for s in (42, 1, 2):
        with np.load(A / folder / "exports" / (name.format(tag, s) + ".npz")) as d:
            code = np.concatenate([d["code_train"], d["code_val"], d["code_test"]], axis=1)
        state = {}
        for v, prefix in enumerate(("encoder.net.", "encoder_v1.net.")):
            net = nn.Sequential(nn.Conv3d(1, 16, 4, 2, 1), nn.GELU(), nn.Conv3d(16, 32, 4, 2, 1), nn.GELU(), nn.Flatten(), nn.Linear(6912, 512))
            with torch.no_grad():
                x = net[:5](torch.from_numpy(scans[v])[:, None]).double().numpy()
                net[5].weight.copy_(torch.from_numpy(np.linalg.lstsq(x, code[v].astype(float), rcond=None)[0].T)); net[5].bias.zero_()
            state |= {prefix + k: w for k, w in net.state_dict().items()}
        run = A / "runs" / name.format(tag, s).rsplit("_step", 1)[0]; run.mkdir(exist_ok=True)
        torch.save({"model": state}, run / "model_20000.pt")
f = "adni_n4_96_codebatch_predict0_{}_c512_20k_j1p5_{}_scanonly_s42_step20000.npz"; rng = np.random.default_rng(3)
if len(sys.argv) > 2:   # the second round: controls that ended later
    for i, (tag, loss) in enumerate((("aimlocal418_small256w0_nomatch", "aeenc"), ("aimplain418_small256w0", "aeenc"), ("aimlocal418_small256w0", "aerecon"), ("aimlocal418_small256w0_itsmove", "aeenc"), ("aimlocal418_small256w0_shared", "aeenc"))):
        with np.load(A / "stage418p/exports" / f.format("aimlocal418_small256w0", "aeenc")) as d:
            np.savez(A / "stage418p/exports" / f.format(tag, loss), **{k: d[k] + (rng.normal(0, d[k].std() * i, d[k].shape).astype(np.float32) if k.startswith("code") else 0) if k.startswith("code") else d[k] for k in d.files})
print("made-up networks are there", flush=True)
job = D / "stage418u/job_after418.sh"; lines = job.read_text().splitlines()
for i, x in enumerate(lines):
    if x.startswith("check $") or x.startswith("check eval"):
        _, path, old = x.split(); real = Path(path.replace("$A", str(A)).replace("$D", str(D)))
        if not real.exists(): lines[i] = ""; continue
        if "/adni/" in str(real) or real.name in ("all371.py", "bias304.py"): lines[i] = f"check {path} {sha(real.read_bytes())}"
        else: assert sha(real.read_bytes()) == old, (path, "is not the cluster's")
job.write_text("\n".join(lines).replace("--jobs 12", "--jobs 5").replace("--jobs 16", "--jobs 5").replace("--jobs 6", "--jobs 5").replace("step 16", "step 5") + "\n")
END
sed -i "s/G\.SUBSETS/40/g" "$D/stage418u/graph418.py"
(cd "$D/stage418u" && sha256sum RULES_U.md *.py groups419.json kept245.json job_after418.sh > frozen_u.sha256)
bash "$D/stage418u/job_after418.sh" ${1:-1}

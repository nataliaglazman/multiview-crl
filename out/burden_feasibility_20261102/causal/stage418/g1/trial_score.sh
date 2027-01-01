#!/bin/bash
# The scoring job of attempt G1 on the made-up people of trial418k.sh, whose job has ended there; the codes are made up, so the two steps that run networks are left to trial_early.sh.   bash trial_score.sh WORK
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd) W=$1 D=out/burden_feasibility_20261102 PY=/home/ng24/miniconda3/envs/monai_env/bin/python
echo 600 > /proc/self/oom_score_adj; ulimit -c 0
R=$W/checkout/$D; mkdir -p "$R"/{stage418m,stage418i} "$R"/adni/stage418i/{exports,exports415,before,curves,input,input_plain} "$R/adni/stage418m/logs"
cp "$S"/{RULES_I.md,score418i.py,job_score418i.sh} "$S"/../{levels_real418.py,levels418.py,one418.py,look418.py,predict418.py,groups419.json} "$R/stage418m/"; cp "$S/RULES_I.md" "$R/stage418i/"
cd "$W/checkout" || exit 1
export PATH=$W/bin:$PATH OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore S409_TRAIN=250 S409_PROCS=4
"$PY" - "$D/adni" <<'END'
import json, sys, numpy as np
from pathlib import Path
A = Path(sys.argv[1]); I = A / "stage418i"; rng = np.random.default_rng(0)
src = lambda s: dict(np.load(A / f"stage333/exports/adni_n4_96_codebatch_predict0_c512_20k_j1p5_aeenc_scanonly_s{s}_step20000.npz"))
def fake(out, s, noise):
    d = src(s)
    for k in ("train", "val", "test"): d[f"code_{k}"] = d[f"code_{k}"] + noise * d[f"code_{k}"].std() * rng.standard_normal(d[f"code_{k}"].shape).astype(np.float32)
    np.savez(out, **d)
name = "adni_n4_96_codebatch_predict0_{}small256w4_c512_20k_{}_aeenc_scanonly_s{}_step{:05d}.npz"
for tag, move, seeds, noise in (("lev418_", "j1p5", (42,), .5), ("raw418_", "j0", (42,), 1.), ("lev418_", "j0", (42, 1, 2), .1), ("pla418_", "j0", (42,), 2.), ("lev418mix_", "j0", (42,), .2)):
    for s in seeds:
        for t in (2000, 4000, 8000, 20000): fake(I / "exports" / name.format(tag, move, s, t), s, noise * 20000 / t)
for s in (42, 1, 2):
    for t in (2000, 4000, 8000): fake(I / "exports415" / name.format("", "j1p5", s, t), s, 10000 / t)
for k in ("raw", "lev", "pla"): fake(I / f"before/before_{k}.npz", 42, 8.)
curve = [{"step": t, "matched": .9, "small": {"validation": {"right": .3}, "training": {"right": .8}}} for t in range(0, 20001, 2000)]
for n in ("a42", "b42", "c42", "d42", "e42", "c1", "c2"): (I / f"curves/{n}.json").write_text(json.dumps({"curve": curve, "partner": curve}))
for f in ("input", "input_plain"): (I / f / "scans.sha256").write_text("x\n")
END
touch "$D/adni/stage418m/logs/untrained.done"
"$PY" - "$D" <<'END' || exit 1
import hashlib, sys
from pathlib import Path
D = Path(sys.argv[1]); sha = lambda b: hashlib.sha256(b).hexdigest()[:12]
job = D / "stage418m/job_score418i.sh"; lines = job.read_text().splitlines()
for i, x in enumerate(lines):
    if x.startswith("check $") or x.startswith("check eval"):
        _, path, old = x.split(); real = Path(path.replace("$A", str(D / "adni")).replace("$D", str(D)))
        if not real.exists(): lines[i] = ""; continue
        if "/adni/" in str(real) or real.name in ("all371.py", "bias304.py"): lines[i] = f"check {path} {sha(real.read_bytes())}"
        else: assert sha(real.read_bytes()) == old, (path, "is not the cluster's")
job.write_text("\n".join(lines).replace("--jobs 14", "--jobs 6").replace("--jobs 16", "--jobs 6").replace("step 12", "step 6") + "\n")
END
(cd "$D/stage418m" && sha256sum RULES_I.md *.py groups419.json job_score418i.sh > frozen_m.sha256); (cd "$D/stage418i" && sha256sum RULES_I.md > frozen_i.sha256)
bash "$D/stage418m/job_score418i.sh"

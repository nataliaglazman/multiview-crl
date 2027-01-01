#!/bin/bash
# Stage 418: the job of RULES_1MM.md on the made-up people of trial418l.sh, whose job has ended there.   bash trial418fine.sh WORK
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd) W=$1 D=out/burden_feasibility_20261102 PY=/home/ng24/miniconda3/envs/monai_env/bin/python
echo 600 > /proc/self/oom_score_adj; ulimit -c 0
R=$W/checkout/$D; mkdir -p "$R/stage418fine"; cp "$S"/{RULES_1MM.md,detail192.py,local418.py,real_k418.py,levels_real418.py,levels418.py,one418.py,look418.py,predict418.py,groups419.json,job418fine.sh} "$R/stage418fine/"
cd "$W/checkout" || exit 1
export PATH=$W/bin:$PATH OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore S409_TRAIN=250 S409_PROCS=4
"$PY" - "$D" <<'END' || exit 1
import hashlib, sys
import numpy as np
from pathlib import Path
D = Path(sys.argv[1]); A = D / "adni"; sha = lambda b: hashlib.sha256(b).hexdigest()[:12]
for v in ("t1", "flair"):   # made-up 1 mm scans: the made-up 2 mm ones, each voxel cut in eight, with noise inside the brain
    for i, s in enumerate(("train", "val", "test")):
        f = A / f"bank_n4_192/{s}_{v}.npy"; f.parent.mkdir(exist_ok=True)
        x = np.load(A / f"bank_n4_96/{s}_{v}.npy").repeat(2, 1).repeat(2, 2).repeat(2, 3).astype(np.float32)
        f.unlink(missing_ok=True); np.save(f, np.where(x != 0, x + np.random.default_rng([i, len(v)]).normal(0, .1, x.shape), 0).astype(np.float16))
        g = A / f"bank_n4_192/{s}_ids.npy"; g.unlink(missing_ok=True); g.write_bytes((A / f"bank_n4_96/{s}_ids.npy").read_bytes())
for s, o in ((42, 1), (1, 2), (2, 42)):
    g = A / f"stage276/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_aeenc5_scanonly_s{s}_step20k.npz"
    if not g.exists(): g.write_bytes((A / f"stage333/exports/adni_n4_96_codebatch_predict0_c512_20k_j1p5_aeenc_scanonly_s{o}_step20000.npz").read_bytes())
W = D / "stage330/maps330.npz"; geo = np.arange(16).reshape(2, 2, 4).repeat(12, 0).repeat(12, 1).repeat(6, 2).astype(np.int16)
geo[[0, -1]] = geo[:, [0, -1]] = -1; geo[:, :, [0, -1]] = -1
W.unlink(missing_ok=True); np.savez(W, GEO16=geo);   # the file there can be a link into another rehearsal
(D / "stage418fine/geo").write_text(hashlib.sha256(geo.tobytes()).hexdigest()[:12])
job = D / "stage418fine/job418fine.sh"; lines = job.read_text().splitlines()
for i, x in enumerate(lines):
    if x.startswith("check $") or x.startswith("check eval"):
        _, path, old = x.split(); real = Path(path.replace("$A", str(A)).replace("$D", str(D)))
        if not real.exists(): lines[i] = ""; continue
        if real.name == "window330.py" and not real.exists(): continue
        if "/adni/" in str(real) or real.name == "maps330.npz" or real.name in ("all371.py", "bias304.py"): lines[i] = f"check {path} {sha(real.read_bytes())}"
        else: assert sha(real.read_bytes()) == old, (path, "is not the cluster's")
job.write_text("\n".join(lines).replace("--jobs 20", "--jobs 6").replace("--jobs 16", "--jobs 6").replace("step 12", "step 6") + "\n")
END
(cd "$D/stage418fine" && sha256sum RULES_1MM.md *.py groups419.json job418fine.sh > frozen_fine.sha256)
cp "$S/../stage330/window330.py" "$D/stage330/"; S418_GEO=$(cat "$D/stage418fine/geo") bash "$D/stage418fine/job418fine.sh"

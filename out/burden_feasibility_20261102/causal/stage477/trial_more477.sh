#!/bin/bash
# Stage 477's extra job itself in the folder that trial477.sh left.   bash trial_more477.sh WORK
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd) C=$(cd "$(dirname "$0")/.." && pwd) W=$1 D=out/burden_feasibility_20261102
export PATH=/home/ng24/miniconda3/envs/monai_env/bin:$PATH PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore CUDA_VISIBLE_DEVICES= MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000 S477_STEPS=100 S477_EVERY=50 S477_TRIAL=1 S477_USUAL=U1 S477_KNOWN=NA42 S477_SIDE=${2:-6} S477_READERS=3
echo 600 > /proc/self/oom_score_adj; cd "$W/checkout" || exit 1
A=$D/adni H=$D/stage477 O=$D/adni/stage477
cp "$S"/{RULES.md,words477.py,run477.py,read477.py,more477.py,styleout418.py,style420.py,job_more477.sh} "$H/"
for x in stage420 stage384 stage355 stage345 stage343 stage340 stage330 stage317 stage305 stage281 stage260 stage222 stage251 stage187 stage288; do mkdir -p "$D/$x"; cp "$C/$x"/*.py "$D/$x/" 2> /dev/null; done; mkdir -p $D/stage304; cp -r "$C/stage304/quick" $D/stage304/
[ -n "${KEEP:-}" ] || rm -rf "$O/more"; rm -rf "$O/DONE_more" "$O"/more.*
P=$(sed -n 's/^export PYTHONPATH=//p' "$H/job_more477.sh"); export OMP_NUM_THREADS=4 PYTHONPATH=$(eval echo "$P"); [ -n "${KEEP:-}" ] || python "$S/world_more477.py" "$A" || exit 1
seal() { (cd "$H" && sha256sum RULES.md words477.py run477.py read477.py more477.py styleout418.py style420.py job_more477.sh > frozen_4.sha256); }
# the known readings of the real networks are not those of a made-up one: put its own reading in, made by another path (scikit-learn is not needed: stage 384's read_one)
seal; job() { bash "$H/job_more477.sh" 2>&1 | cut -c1-260; }
echo "== the known readings are the real networks': it has to stop"; job
sed -i "s|^KNOWN = .*|KNOWN = json.loads(open('$W/known.json').read())|" "$H/more477.py"; PYTHONPATH=$(eval echo "$P") OMP_NUM_THREADS=3 python - "$A" "$W" <<'P2'
import json, sys, numpy as np
from pathlib import Path
import read384 as Q, more477 as M, read477 as R
A, O = Path(sys.argv[1]), Path(sys.argv[1]) / "stage384"
with np.load(R.files_of(A, "NA42")[20000]) as d: x = np.concatenate([d[f"code_{s}"] for s in R.SPLITS], 1).astype(float)
p, both = Q.people_of(O, "all"), {}
for v in (0, 1):
    k = []
    for fit, _ in p.folds:
        z = (x[v] - x[v][fit].mean(0)) / x[v][fit].std(0); k.append(z @ z.T)
    both |= {f"all_{v}": np.stack(k), f"all_{v}_columns": np.full(5, 512.)}
np.savez(O / "local/gram_net.npz", **both)
json.dump({"NA42": {h: float(1 - Q.read_one(O, ["net"], h, "all")[0].mean()) for h in ("side", "T1", "FLAIR")}}, open(Path(sys.argv[2]) / "known.json", "w")); print("read by stage 384's own function")
P2
seal; echo "== with its own"; job; cat "$O/more.txt" | cut -c1-330
echo "== cleaned codes .002 apart"; rm "$O/DONE_more" "$O/more/NA42.npz"; f=$A/stage418style/style_run/style/q42x.npz; cp "$f" "$W/k.npz"; python -c "import sys, numpy as np; np.savez(sys.argv[1], clean=np.load(sys.argv[1])['clean'] + .002)" "$f"; job | tail -n 2; cp "$W/k.npz" "$f"; rm -f "$O/more/NA42.npz"
echo TRIAL DONE

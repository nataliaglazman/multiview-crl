#!/bin/bash
# Stage 477's extra job, second version, itself in the folder that trial477.sh and trial_more477.sh left (made-up scans and networks).   bash trial_more477_2.sh WORK
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd) C=$(cd "$(dirname "$0")/.." && pwd) W=$1 D=out/burden_feasibility_20261102
export PATH=/home/ng24/miniconda3/envs/monai_env/bin:$PATH PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore CUDA_VISIBLE_DEVICES= MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000 S477_STEPS=100 S477_EVERY=50 S477_TRIAL=1 S477_USUAL=U1 S477_KNOWN=NA42 S477_SIDE=6 S477_READERS=5
echo 600 > /proc/self/oom_score_adj; cd "$W/checkout" || exit 1
A=$D/adni H=$D/stage477 O=$D/adni/stage477
cp "$S"/{RULES.md,words477.py,run477.py,read477.py,more477_2.py,weights477.json,styleout418.py,style420.py,job_more477_2.sh} "$H/"; cp "$S/more477.py" "$H/more477.py"
rm -rf "$O/more2" "$O/DONE_more2" "$O"/more2.*
export OMP_NUM_THREADS=4 PYTHONPATH=$(eval echo "$(sed -n 's/^export PYTHONPATH=//p' "$H/job_more477_2.sh")")
seal() { (cd "$H" && sha256sum RULES.md words477.py run477.py read477.py more477_2.py weights477.json styleout418.py style420.py job_more477_2.sh > frozen_5.sha256); }
job() { bash "$H/job_more477_2.sh" 2>&1 | cut -c1-260; }
[ -e "$O/more/NA42.npz" ] || python "$H/more477.py" read NA42 "$O" --adni "$A" | tail -n 1   # the first version's reading, which the last rehearsal took away
seal; echo "== the known readings are the real networks': it has to stop"; job
sed -i "s|^KNOWN = .*|KNOWN = json.loads(open('$W/known_2.json').read())|" "$H/more477_2.py"
python - "$A" "$W" "$C" <<'P2'
import json, sys, numpy as np   # another path: stage 384's read_one (its saved products), averaged by stage 415's own function
from pathlib import Path
import read384 as Q
O = Path(sys.argv[1]) / "stage384"
sys.path.insert(0, f"{sys.argv[3]}/stage471")
import look471, read415
names, w = read415.groups_of()
json.dump({"NA42": {h: float((1 - Q.read_one(O, ["net"], h, "all")[0]) @ w[:253, names.index(read415.MAIN)]) for h in ("side", "T1", "FLAIR")}}, open(Path(sys.argv[2]) / "known_2.json", "w")); print("read by stage 384's own function")
P2
seal; echo "== with its own: it has to pass"; job; cut -c1-420 "$O/more2.txt"
echo "== one plain mean of the first version 1e-6 apart: it has to stop"; rm "$O/DONE_more2"; cp "$O/more/B1.npz" "$W/b.npz"
python -c "import sys, numpy as np; d = dict(np.load(sys.argv[1])); d['as it is, T1'] = d['as it is, T1'] + 1e-6; np.savez(sys.argv[1], **d)" "$O/more/B1.npz"; job | tail -n 2; cp "$W/b.npz" "$O/more/B1.npz"
echo "== cleaned codes .002 apart: it has to stop"; rm -f "$O/DONE_more2" "$O/more2/NA42.npz"; f=$A/stage418style/style_run/style/q42x.npz; cp "$f" "$W/k.npz"
python -c "import sys, numpy as np; np.savez(sys.argv[1], clean=np.load(sys.argv[1])['clean'] + .002)" "$f"; job | tail -n 2; cp "$W/k.npz" "$f"; rm -f "$O/more2/NA42.npz"
echo "== the weights changed after the seal: it has to stop"; sed -i 's/0.0036/0.0037/' "$H/weights477.json"; job | tail -n 1
echo TRIAL DONE

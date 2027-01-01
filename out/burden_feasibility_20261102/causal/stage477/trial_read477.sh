#!/bin/bash
# Stage 477's reading job on made-up codes: the early look, the whole job, a copy missing, exchanged people, a changed usual network.   bash trial_read477.sh WORK      WORK: a new folder
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd) W=$1 D=out/burden_feasibility_20261102 C=$(cd "$(dirname "$0")/.." && pwd)
[ ! -e "$W" ] || { echo "$W exists"; exit 1; }
export PATH=/home/ng24/miniconda3/envs/monai_env/bin:$PATH PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore CUDA_VISIBLE_DEVICES= S477_STEPS=20000 S477_SIDE=${2:-3} S477_THREADS=1
echo 600 > /proc/self/oom_score_adj
mkdir -p "$W"; cp -r ~/s364_mock2/checkout "$W/checkout"; cd "$W/checkout" || exit 1
R=$D A=$D/adni H=$D/stage477 O=$D/adni/stage477; mkdir -p "$H"; cp "$S"/{RULES.md,words477.py,read477.py,recount477.py,job_read477.sh} "$H/"
for x in stage364 stage355 stage345 stage343 stage340 stage330 stage317 stage305 stage281 stage260 stage222 stage251 stage187 stage288; do mkdir -p "$R/$x"; cp "$C/$x"/*.py "$R/$x/" 2> /dev/null; done
P=$H:$R/stage364:$R/stage355:$R/stage345:$R/stage343:$R/stage340:$R/stage330:$R/stage317:$R/stage305:$R/stage281:$R/stage260:$R/stage222:$R/stage251:$R/stage187:$R/stage288:$R/stage90:$R:out/regional_pilot_20261028/shim:.
OMP_NUM_THREADS=2 PYTHONPATH=$P python "$S/world477.py" "$A" || exit 1
mkdir -p "$A/stage364/parts" "$W/usual/parts"
for s in 1 2 3; do OMP_NUM_THREADS=1 PYTHONPATH=$P python "$H/read477.py" read U$s "$W/usual" --adni "$A" > /dev/null & done; wait
python - "$W/usual/parts" "$A/stage364/parts" <<'P2'
import sys, numpy as np
from pathlib import Path
for s in (1, 2, 3):   # as if saved by stage 364: more steps, the last one this
    d = np.load(Path(sys.argv[1]) / f"U{s}.npz"); np.savez(Path(sys.argv[2]) / f"con_32_s{s}.npz", r=np.concatenate([d["r"] * 0, d["r"]]))
P2
seal() { (cd "$H" && sha256sum RULES.md words477.py read477.py recount477.py job_read477.sh > frozen_3.sha256); }; seal
job() { bash "$H/job_read477.sh" "$@" 2>&1 | cut -c1-300; }
echo "== early look"; job look
echo "== a copy of B missing"; mv "$O/DONE_B2" "$W/"; job all | tail -n 1; mv "$W/DONE_B2" "$O/"
echo "== all"; time job all; cat "$O/result.txt"; tail -n 5 "$O/logs/recount.log"
echo "== a usual network that reads .001 apart"; rm "$O/DONE_read"; f=$A/stage364/parts/con_32_s2.npz; cp "$f" "$W/k.npz"; python -c "import sys, numpy as np; d = np.load(sys.argv[1]); np.savez(sys.argv[1], r=d['r'] + .001)" "$f"; job all | tail -n 1; cp "$W/k.npz" "$f"
echo "== a network without spots that reads something"; f=$O/parts/NB1.npz; cp "$f" "$W/k.npz"; python -c "import sys, numpy as np; d = dict(np.load(sys.argv[1])); d['r'] = d['r'] * 0 + .2; np.savez(sys.argv[1], **d)" "$f"; job all | tail -n 1; cp "$W/k.npz" "$f"
echo TRIAL DONE

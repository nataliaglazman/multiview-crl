#!/bin/bash
# job367.sh itself in a mock checkout on made-up people. bash mock367.sh WORK_FOLDER
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd) W=$1 PY=/home/ng24/miniconda3/envs/monai_env/bin/python CAUSAL=$(dirname "$HERE") ROOT=$(cd "$HERE/../../../.." && pwd) D=out/burden_feasibility_20261102
[ ! -e "$W" ] || { echo "$W exists"; exit 1; }
C=$W/checkout; mkdir -p "$W/bin" "$C/$D/stage367" "$C/$D/adni"
for x in training models data eval utils; do ln -s "$ROOT/$x" "$C/$x"; done; ln -s "$ROOT/out/regional_pilot_20261028" "$C/out/"
for f in "$ROOT/$D"/*.py; do ln -s "$f" "$C/$D/"; done
for s in 90 187 222 251 260 281 288 305 317 330; do ln -s "$CAUSAL/stage$s" "$C/$D/stage$s"; done
cp "$HERE"/{one367.py,recount367.py,job367.sh,rules367.md} "$C/$D/stage367/"
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
cd "$C"; P=$D/stage367:$D/stage330:$D/stage187
PYTHONPATH=$P "$PY" "$HERE/test367.py" units && PYTHONPATH=$P "$PY" "$HERE/test367.py" world "$C/$D" || exit 1
printf '#!/bin/bash\nif [ "$1" = -c ]; then shift 2; exec %s %s/test367.py driver "$@"; fi\nexec %s "$@"\n' "$PY" "$HERE" "$PY" > "$W/bin/python"; chmod +x "$W/bin/python"
export PATH=$W/bin:$PATH S367_JOBS=6 S367_THREADS=8 S367_WAIT=1
# first pass: the made-up stored scores are zeros, so gate R must stop it; its own scores then stand in for the stored ones
( sleep 1; until grep -qs "GATE R FAILS" "$D/adni/stage367/logs/reads.log"; do sleep .2; done; "$PY" - "$D/adni" "$CAUSAL/stage367" <<'P'
import json, pickle, sys
from pathlib import Path
sys.path.insert(0, sys.argv[2])
import one367 as M
a = Path(sys.argv[1]); g = pickle.loads((a / "stage367/parts/gate_r.pkl").read_bytes()); f = a / "stage330/score_r2.json"; r = json.loads(f.read_text())
for k in g:
    for c, v in zip(M.SIX.values(), g[k]["again"]):
        r["tables"]["own"]["per_measure"][k][r["names"].index(c)] = v
f.write_text(json.dumps(r))
P
) &
bash "$D/stage367/job367.sh"
tail -n 3 "$D"/adni/stage367/logs/*.log | cut -c1-300

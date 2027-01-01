#!/bin/bash
# Stage 321, step 1 (rules: NOTES.md): the second visits at the four sizes, their residual channel, and gate 1.
# On the PC; about 17 GB in OUT. Stops at the first failure. Usage: bash prepare321.sh [OUT] [WORKERS]
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
OUT=${1:-/data/natalia/synthetic_banks/stage321}
WORKERS=${2:-4}
PY=${PY:-/home/ng24/miniconda3/envs/monai_env/bin/python}
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:. CUDA_VISIBLE_DEVICES= PYTHONWARNINGS=ignore
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BANK_WORKERS=$WORKERS
free=$(df --output=avail -BG "$(dirname "$OUT")" | tail -1 | tr -dc 0-9)
[ "$free" -ge 40 ] || { echo "only $free GB free beside $OUT"; exit 1; }
echo "$(date '+%F %T') rendering into $OUT"
"$PY" $D/causal/stage321/visit321.py render --out "$OUT" --workers "$WORKERS"
for size in r90 r60 r30 r00; do
    echo "$(date '+%F %T') residual channel, $size"
    "$PY" $D/residual_bank.py "$OUT/$size" t1_04 flair --frozen-from $D/bank_causal_nofield_fixedpos
done
echo "$(date '+%F %T') gate 1"
OMP_NUM_THREADS=2 "$PY" $D/causal/stage321/visit321.py check --out "$OUT"
echo "$(date '+%F %T') PREPARE DONE"

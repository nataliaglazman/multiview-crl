#!/bin/bash
# One CPU job, twelve concurrent fits, one BLAS thread per fit.
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
O=$D/adni/stage269
mkdir "$O"
export PYTHONPATH=$D/stage269:$D/stage268:$D/stage251:$D/stage240:$D/stage187:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 THREADS=1 PYTHONUNBUFFERED=1
echo "$(date '+%F %T') stage 269 started"
python "$D/stage269/score269.py" --adni "$D/adni" > "$O/score.log" 2>&1
grep -q '^SCORE 269 complete' "$O/score.log"
for f in "$O/score.json" "$O/rules.txt"; do
    test -s "$f"
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then echo "Blocked possible subject ID"; exit 1; fi
done
touch "$O/DONE"
echo "$(date '+%F %T') stage 269 scoring DONE"

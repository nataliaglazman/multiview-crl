#!/bin/bash
# One CPU job, with the current study's original FreeSurfer readout.
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
O=$D/adni/stage268
mkdir "$O"
export PYTHONPATH=$D/stage268:$D/stage251:$D/stage240:$D/stage187:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 THREADS=8 PYTHONUNBUFFERED=1
echo "$(date '+%F %T') stage 268 started"
python "$D/stage268/score268.py" --adni "$D/adni" > "$O/score.log" 2>&1
grep -q '^SCORE 268 complete' "$O/score.log"
for f in "$O/score.json" "$O/rules.txt"; do
    test -s "$f"
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then echo "Blocked possible subject ID"; exit 1; fi
done
touch "$O/DONE"
echo "$(date '+%F %T') stage 268 scoring DONE"

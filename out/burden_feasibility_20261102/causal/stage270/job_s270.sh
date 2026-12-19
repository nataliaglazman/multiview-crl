#!/bin/bash
# One CPU job, comparing four FreeSurfer readouts independently per view and seed.
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
O=$D/adni/stage270
mkdir "$O"
export PYTHONPATH=$D/stage270:$D/stage268:$D/stage260:$D/stage251:$D/stage240:$D/stage187:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 THREADS=1 PYTHONUNBUFFERED=1
echo "$(date '+%F %T') stage 270 started"
python "$D/stage270/score270.py" --adni "$D/adni" > "$O/score.log" 2>&1
grep -q '^SCORE 270 complete' "$O/score.log"
for f in "$O/score.json" "$O/rules.txt"; do
    test -s "$f"
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then echo "Blocked possible subject ID"; exit 1; fi
done
touch "$O/DONE"
echo "$(date '+%F %T') stage 270 scoring DONE"

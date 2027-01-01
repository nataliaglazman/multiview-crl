#!/bin/bash
# Stage 388, ONE CPU job of at most 1 hour (rules: RULES.md). Saved codes only, nothing trained. Group results only; it refuses to finish if an output holds a subject ID.
# Always exits 0 (a non-zero exit makes Run:ai start the pod again); the last line of the log says how it ended.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102; A=$D/adni O=$D/adni/stage388 H=$D/stage388
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
(cd "$H" && sha256sum -c --quiet sent.sha256) || stop "a file of this stage is not the tested one"
export PYTHONPATH=$H:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1
echo "$(date '+%F %T') START stage 388 on $(hostname); rules $(sha256sum "$H/RULES.md" | cut -c1-64)"
(cd "$D" && sha256sum stage281/core281.py stage260/score260.py stage187/code_to_code.py panel_check.py | cut -c1-12,65- | tr '\n' ' '); echo
# check 4 first, on the worlds that the ranges in RULES.md come from; no real code is opened before it has passed here
if [ ! -s "$O/made.json" ]; then timeout 1200 python "$H/worlds388.py" "$O/made.json" 2>&1 || stop "the made-up worlds"; fi
grep -q '"passes": true' "$O/made.json" || stop "check 4 fails; no real code was read"
timeout 2100 python "$H/lacks388.py" real "$O/result.json" --adni "$A" --made "$O/made.json" --files "$H/files388.json" 2>&1 || stop "the real codes"
for f in "$O"/*.json "$A/logs/stage388.log"; do if grep -qaE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then stop "$f holds a subject ID"; fi; done
echo "$(date '+%F %T') JOB DONE"

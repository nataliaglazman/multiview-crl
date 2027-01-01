#!/bin/bash
# Stage 418, attempt 24 (rules: RULES_L9.md): processor job, a few minutes: the fixed lines from one scan's local detail to the other's, and how well they guess new people.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
export D=out/burden_feasibility_20261102
export A=$D/adni H=$D/stage418ps O=$D/adni/stage418p
say() { echo "$(date '+%F %T') $*"; }
stop() { say "JOB FAILED: $*"; exit 0; }
(cd "$H" && sha256sum -c --quiet frozen_ps.sha256) || stop "a frozen file changed"
(cd "$O" && sha256sum -c --quiet targets_local.npz.sha256) || stop "the targets are missing or changed"
for pair in stage409b/layers409.py:bcf613529532 stage90/panel_check.py:92e7c6423f08 stage384/read384.py:1a04d9eb9c43 stage355/spots355.py:c69f6529f12f stage340/spot340.py:3c23bb5a72d7 stage343/spots343.py:88c5921f8e9f \
    stage330/window330.py:4ae52d88c660 stage260/score260.py:1b4d75bfdf3e stage187/code_to_code.py:161ddf192cb7 stage364/banks.sha256:d1ec770d34d4 stage406/read406.py:6a46f8b67c24 stage400/read400.py:3bec8d4ddf11; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
export CUDA_VISIBLE_DEVICES= PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
export PYTHONPATH=$H:$D/stage409b:$D/stage406:$D/stage400:$D/stage384:$D/stage376:$D/stage371:$D/stage375:$D/stage344:$D/stage339:$D/stage328:$D/stage331:$D/stage323:$D/stage318:$D/stage317:$D/stage305:$D/stage304/quick:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D/stage355:$D/stage345:$D/stage343:$D/stage340:$D/stage330:$D/stage410:$D:out/regional_pilot_20261028/shim:.:$A/stage115/vendor
say "START stage 418, attempt 24, the lines, on $(hostname)"
python "$H/shared418.py" --adni "$A" --targets "$O/targets_local.npz" --out "$O/shared_local.npz" > "$O/logs/shared.log" 2>&1 || stop "$(tail -n 1 "$O/logs/shared.log" | cut -c1-250)"
[ "$(grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' "$O/logs/shared.log")" = 0 ] || stop "an output holds a subject ID"
(cd "$O" && sha256sum shared_local.npz > shared_local.npz.sha256) || stop "checksums"
cat "$O/logs/shared.log"
say "JOB DONE"

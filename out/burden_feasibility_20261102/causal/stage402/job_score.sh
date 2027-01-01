#!/usr/bin/env bash
# One CPU job after the three completed exports. Only group results are transferred.
set -euo pipefail
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage402
H=$D/stage402
exec >> "$O/score.log" 2>&1
echo "$(date -u) start score"
trap 'echo "FAILED score line $LINENO"' ERR
for seed in 42 1 2; do test -f "$O/DONE_s$seed"; done
(cd "$H" && sha256sum -c --quiet score.sha256 train.sha256)
check() { test "$(sha256sum "$1" | cut -c1-12)" = "$2"; }
check "$A/bank_n4_64/manifest.csv" 23f7a76184c5
check "$A/stage105/anchors.csv" 9b483b2b54c1
check "$A/stage138/freesurfer.csv" c121d1fd11f4
check "$D/stage304/quick/both304.py" 584935bd9093
check "$D/stage281/core281.py" f670bf5e227f
check "$D/stage260/score260.py" 1b4d75bfdf3e
check "$D/stage187/adni_anchors.py" da8b2c4ebbc8
check "$D/stage187/own_parts.py" 11daf0021267
check "$D/stage90/panel_check.py" 92e7c6423f08
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6 THREADS=6
export PYTHONPATH=$H:$D/stage304/quick:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D:out/regional_pilot_20261028/shim:.
python "$H/score402.py" "$A"
python "$H/recount402.py" "$O" | tee "$O/recount.txt"
if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$O/result.json" "$O/recount.txt" "$O/by_measure.csv"; then
    echo "unexpected ID in output"
    exit 1
fi
echo "$(date -u) DONE score"
touch "$O/DONE_score"

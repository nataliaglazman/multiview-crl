#!/bin/bash
# Stage 155 (rules in HANDOFF section 6, written 7 Dec about 22:40, before this code ran): stage 149's read map,
# unchanged, on stage 97's 7- and 8-unit charts of the M10 codes. Waits until no other heavy report runs on the PC
# (S16's grid first; never beside stage 153's or 154's PC runs) and the load is under 8, then in the rules' order:
# the toy test; parity with stage 149 (nothing is scored unless it passes); the 20 charts (rules H7, H8) and the
# curve ceiling (d); the unique shares; the summary.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage155
PY=${PY:-/home/ng24/miniconda3/envs/monai_env/bin/python}
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:.
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
exec 9> "$S/run.lock"
flock -n 9 || { echo "$(date '+%F %T') another stage 155 run holds $S/run.lock"; exit 1; }
HEAVY='resolution_sim\.py|rev_map\.py|both_views\.py|code_to_code\.py|name_content\.py|swap_tests\.py|read_map\.py'
HEAVY+='|cond_map\.py|parcel_map\.py|region_map\.py|crop_rules\.py|factor_map\.py|nonlinear_complete\.py'
HEAVY+='|style_audit\.py|score_codes\.sh|run_pc\.sh|chart_check\.py|causal_bundle\.py|pool_check\.py|tabular_benchmark'
busy() {
    pgrep -f "$HEAVY" > /dev/null || awk '{exit !($1 > 8)}' /proc/loadavg
}
echo "$(date '+%F %T') waiting for the PC (S16's grid and other heavy reports; load under 8)"
waited=0
while true; do
    while busy; do
        sleep 120
        waited=$((waited + 2))
        if [ $((waited % 60)) -eq 0 ]; then echo "$(date '+%F %T') still waiting ($waited min)"; fi
    done
    sleep $((60 + RANDOM % 120))  # another waiting run may start at the same moment
    busy || break
done
C="nice -n 10 $PY $S/chart_map.py"
echo "$(date '+%F %T') the toy test"
nice -n 10 "$PY" "$S/test_chart_map.py" > "$S/test.txt" 2>&1 || {
    echo "$(date '+%F %T') the toy test fails: nothing is scored"
    exit 1
}
echo "$(date '+%F %T') parity with stage 149"
$C parity --jobs 4 || {
    echo "$(date '+%F %T') parity fails: nothing is scored"
    $C rules > /dev/null
    exit 1
}
echo "$(date '+%F %T') the 20 charts (rules H7, H8) and the curve ceiling (d)"
$C score --jobs 6 || exit 1
$C rules > /dev/null
echo "$(date '+%F %T') the unique shares (described)"
$C unique --jobs 6 || exit 1
$C rules > /dev/null
echo "$(date '+%F %T') stage 155 scored: $S/summary.txt"

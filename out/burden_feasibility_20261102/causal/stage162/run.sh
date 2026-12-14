#!/bin/bash
# Stage 162 (rules in HANDOFF section 6, written 8 Dec about 15:45, before this code ran): longitudinal step 0 on the
# synthetic main bank. In the rules' order: the unit tests; the three arms rendered (arm R replays visit 1 first:
# L0 a, b stop the run); their residuals from the main bank's mask, basis and scale; every code through visit 2 (GPU);
# stage 97's 7-unit charts refitted (GPU); the visit-1 labels (written before any visit-2 read); the readouts; the
# summary (L0 c, then L1-L3). Waits for the PC first (load under 8, no other heavy report).
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage162
PY=${PY:-/home/ng24/miniconda3/envs/monai_env/bin/python}
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:.
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 BANK_WORKERS=4
exec 9> "$S/run.lock"
flock -n 9 || { echo "$(date '+%F %T') another stage 162 run holds $S/run.lock"; exit 1; }
HEAVY='resolution_sim\.py|rev_map\.py|both_views\.py|code_to_code\.py|name_content\.py|swap_tests\.py|read_map\.py'
HEAVY+='|cond_map\.py|parcel_map\.py|region_map\.py|crop_rules\.py|factor_map\.py|nonlinear_complete\.py|chart_map\.py'
HEAVY+='|style_audit\.py|score_codes\.sh|run_pc\.sh|chart_check\.py|causal_bundle\.py|pool_check\.py|tabular_benchmark'
busy() {
    pgrep -f "$HEAVY" > /dev/null || awk '{exit !($1 > 8)}' /proc/loadavg
}
wait_pc() {
    echo "$(date '+%F %T') waiting for the PC (load under 8, no other heavy report)"
    local waited=0
    while true; do
        while busy; do
            sleep 120
            waited=$((waited + 2))
            if [ $((waited % 60)) -eq 0 ]; then echo "$(date '+%F %T') still waiting ($waited min)"; fi
        done
        sleep $((30 + RANDOM % 60))
        busy || break
    done
}
L="nice -n 10 $PY $S/longitudinal.py"
echo "$(date '+%F %T') unit tests"
nice -n 10 "$PY" -m unittest "$S/test_longitudinal.py" > "$S/test.txt" 2>&1 || {
    echo "$(date '+%F %T') unit tests fail: nothing runs"; exit 1; }
wait_pc
for arm in R I P; do
    echo "$(date '+%F %T') render arm $arm"
    $L render "$arm" --workers 4 2>&1 | grep -v -i warn | grep -v '^done '
    echo "$(date '+%F %T') residuals of arm $arm (the main bank's mask, basis and scale)"
    nice -n 10 "$PY" "$D/residual_bank.py" "$S/banks/$arm" "t1_04" flair --frozen-from "$D/bank_causal_nofield_fixedpos"
done
echo "$(date '+%F %T') encode (GPU)"
$L encode
echo "$(date '+%F %T') charts (GPU)"
$L charts
wait_pc
echo "$(date '+%F %T') labels (visit 1 only)"
$L labels
echo "$(date '+%F %T') readouts"
$L readout
echo "$(date '+%F %T') summary"
$L summary
echo "$(date '+%F %T') STAGE 162 DONE"

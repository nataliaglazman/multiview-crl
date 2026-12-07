#!/bin/bash
# Stage 154 part A0 (rules in HANDOFF section 6, written 7 Dec about 22:45, before this code ran): the synthetic control
# on the PC. Waits until no other heavy report runs on the PC (S16's grid first; never beside stage 155's run or a
# report audit) and the load is under 8, as stage 155's run.sh waits; then the tests (nothing runs unless they pass),
# A0 (6 jobs x 2 threads, nice 10) and rule P2 on it.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage154
PY=${PY:-/home/ng24/miniconda3/envs/monai_env/bin/python}
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:.
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
exec 9> "$S/run.lock"
flock -n 9 || { echo "$(date '+%F %T') another stage 154 run holds $S/run.lock"; exit 1; }
HEAVY='resolution_sim\.py|rev_map\.py|chart_map\.py|unique_share\.py|code_to_code\.py|name_content\.py|swap_tests\.py'
HEAVY+='|read_map\.py|cond_map\.py|parcel_map\.py|region_map\.py|crop_rules\.py|factor_map\.py|nonlinear_complete\.py'
HEAVY+='|style_audit\.py|score_codes\.sh|run_pc\.sh|chart_check\.py|causal_bundle\.py|pool_check\.py|tabular_benchmark'
busy() {
    pgrep -f "$HEAVY" > /dev/null || awk '{exit !($1 > 8)}' /proc/loadavg
}
echo "$(date '+%F %T') waiting for the PC (S16's grid, stage 155's run and other heavy reports; load under 8)"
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
echo "$(date '+%F %T') the tests"
nice -n 10 "$PY" -m unittest -q "$S/test_both_views.py" > "$S/test.txt" 2>&1 || {
    echo "$(date '+%F %T') the tests fail: A0 does not run"
    exit 1
}
echo "$(date '+%F %T') part A0"
nice -n 10 "$PY" "$S/both_views.py" synthetic "$S/synthetic.json" --jobs 6 --threads 2 > "$S/synthetic.log" 2>&1 || {
    echo "$(date '+%F %T') A0 failed (see $S/synthetic.log)"
    exit 1
}
"$PY" "$S/both_views.py" rules "$S/synthetic.json" --summary "$S/rules_synthetic.txt"
echo "$(date '+%F %T') stage 154 A0 done: $S/rules_synthetic.txt"

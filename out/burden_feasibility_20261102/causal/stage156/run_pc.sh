#!/bin/bash
# Stage 156 on the PC (rules in HANDOFF section 6, written 8 Dec about 09:45 and part D about 10:40, before this ran).
# Waits until no other heavy report runs and the load is under 8; then the tests (nothing runs unless they pass), parity
# against stages 145 and 149 (nothing is submitted unless it passes), the submission of the ADNI job (the user said
# "and then run all of it"), part D on the synthetic bank (rules D1, D2) and its rules.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage156
PY=${PY:-/home/ng24/miniconda3/envs/monai_env/bin/python}
export PYTHONPATH=$S:$D:out/regional_pilot_20261028/shim:.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec 9> "$S/run.lock"
flock -n 9 || { echo "$(date '+%F %T') another stage 156 run holds $S/run.lock"; exit 1; }
HEAVY='resolution_sim\.py|rev_map\.py|chart_map\.py|unique_share\.py|code_to_code\.py|name_content\.py|swap_tests\.py'
HEAVY+='|read_map\.py|cond_map\.py|parcel_map\.py|region_map\.py|crop_rules\.py|factor_map\.py|nonlinear_complete\.py'
HEAVY+='|style_audit\.py|score_codes\.sh|run_pc\.sh|chart_check\.py|causal_bundle\.py|pool_check\.py|tabular_benchmark'
HEAVY+='|both_views\.py'
busy() {
    pgrep -f "$HEAVY" | grep -vx "$$" > /dev/null || awk '{exit !($1 > 8)}' /proc/loadavg
}
echo "$(date '+%F %T') waiting for the PC (other heavy reports; load under 8)"
while busy; do sleep 120; done
echo "$(date '+%F %T') the tests"
nice -n 10 "$PY" -m unittest -q "$S/test_region_adni.py" > "$S/test.txt" 2>&1 || {
    echo "$(date '+%F %T') the tests fail: nothing runs"
    exit 1
}
echo "$(date '+%F %T') parity"
nice -n 10 "$PY" "$S/region_adni.py" parity "$S/parity" --jobs 8 > "$S/parity.log" 2>&1
if grep -q "^parity: passes" "$S/parity/parity.txt" 2> /dev/null; then
    echo "$(date '+%F %T') parity passes: submitting the ADNI job"
    bash "$S/submit_s156.sh" > "$S/submit.log" 2>&1 || echo "$(date '+%F %T') submission refused (see $S/submit.log)"
else
    echo "$(date '+%F %T') parity fails (see $S/parity/parity.txt): nothing is submitted"
fi
echo "$(date '+%F %T') part D on the synthetic bank"
mkdir -p "$S/synthetic"
nice -n 10 "$PY" "$S/region_adni.py" synthetic "$S/synthetic/d_synthetic.json" --jobs 8 > "$S/synthetic.log" 2>&1 || {
    echo "$(date '+%F %T') part D failed (see $S/synthetic.log)"
    exit 1
}
"$PY" "$S/region_adni.py" rules --synthetic "$S/synthetic/d_synthetic.json" --parity "$S/parity" \
    --summary "$S/rules_synthetic.txt"
echo "$(date '+%F %T') stage 156 on the PC done: $S/rules_synthetic.txt"

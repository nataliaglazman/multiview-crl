#!/bin/bash
# Stage 286, early read (added 21 Dec 12:45, after the rules, before any arm was read; no rule changes). G128's runs
# started at 12:20, four hours late (stage 284's training ran long), and go at 0.84 s a step on the loaded PC, so they
# end about 17:00. The arms already on disk are read now with the same reader and the same rules, G128 left out
# (rules286.py without --logs): R (stage 275's codes and their untrained floor) and G10 (stage 277's E10).
# run286.sh's score step later reads every arm again into run/reads.json; these numbers must come back the same.
#   nohup bash out/burden_feasibility_20261102/causal/stage286/early286.sh > out/burden_feasibility_20261102/causal/stage286/logs/early.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage286
echo $$ > $S/early.pid
PY=$HOME/miniconda3/envs/monai_env/bin/python
BASE=$D:out/regional_pilot_20261028/shim:.
P=ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_codebatch_predict0
TOOLS='chart_check\.py|causal_bundle\.py|pool_check\.py|panel_check\.py|tabular_benchmark|nonlinear_complete\.py|style_audit\.py|reads275\.py|run271\.py|score2[0-9][0-9]\.py'
while grep -qE "$TOOLS" <<< "$(ps -C python,python3 -o args=)"; do
    echo "$(date '+%F %T') another scoring is running on the PC; waiting"; sleep 120
done
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
codes=()
for s in 66 67 68 69 70 71 72 73 74 75; do codes+=("g10_s$s=$D/causal/${P}_c10_20k_s$s.npz"); done
for s in 166 167 168 169 170; do codes+=("r275_s$s=$S/codes/r275_s$s.npz" "fr275_s$s=$S/codes/fr275_s$s.npz"); done
REF=$D/causal/ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1_c8_20k_a100_s6.npz
echo "$(date '+%F %T') reading ${#codes[@]} codes"
PYTHONPATH=$BASE $PY $S/read286.py read $S/run/reads_early.json --refs $REF --codes "${codes[@]}" --jobs 6 \
    > $S/logs/reads_early.txt 2>&1 || { echo "FAILED: reads"; exit 1; }
PYTHONPATH=$BASE $PY $S/rules286.py $S/run/reads_early.json --summary $S/run/rules_early.txt > /dev/null \
    || { echo "FAILED: rules"; exit 1; }
echo "$(date '+%F %T') STAGE 286 EARLY READ DONE"

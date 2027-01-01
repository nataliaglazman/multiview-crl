#!/bin/bash
# Stage 326's pilot below 40% (NOTES.md, "The training length changed"): five whole-brain runs of 50,000 steps, started by long326.sh
# pilot TAG, whose PID is in long_pilot.pid.
#   bash causal/stage326/pilotlong326.sh s326a20 early    when all five have reached step 20,000: writes the codes of steps 10,000 and
#                                                         20,000 from the kept networks and reads the first half of the rule
#   bash causal/stage326/pilotlong326.sh s326a20 end      when the runner has finished: reads the rule
# It stops nothing itself.   ROOT, RUNS, S326_CODES, S326_SEEDS: only for tests.
set -euo pipefail
cd "${ROOT:-/home/ng24/projects/multiview-crl}"
TAG=${1:?usage: pilotlong326.sh TAG early|end} WHEN=${2:?early or end}
D=out/burden_feasibility_20261102
S=$D/causal/stage326
RUNS=${RUNS:-/data/natalia/synthetic_banks/stage326/runs}
PY=$HOME/miniconda3/envs/monai_env/bin/python
P=ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_${TAG}_codebatch_predict0_c11_50k_s
read -r -a STEPS <<< "${S326_CODES:-10000 20000}"
SEEDS=${S326_SEEDS:-16 17 18 19 20}
echo 700 > /proc/self/oom_score_adj
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONWARNINGS=ignore
alive() { kill -0 "$(cat $S/long_pilot.pid)" 2> /dev/null; }
if [ "$WHEN" = early ]; then
    for s in $SEEDS; do   # the kept network of the last step to read is written before the log's next line: wait for that line
        last=$(printf 'model_%05d.pt' "${STEPS[-1]}")
        until [ -s "$RUNS/$P$s/$last" ] && [ $(( $(date +%s) - $(stat -c %Y "$RUNS/$P$s/$last") )) -ge 20 ]; do
            alive || [ -s "$RUNS/$P$s/$last" ] || { echo "$(date '+%F %T') the runner ended before seed $s kept $last"; tail -n 3 $S/logs/long_pilot_${TAG#s326}.log; exit 1; }
            sleep 20
        done
        PYTHONPATH=$D/causal/stage267:$D:out/regional_pilot_20261028/shim:. nice -n 5 "$PY" $S/codes326.py "$RUNS/$P$s" $S/bundles "${STEPS[@]}" > $S/logs/codes_early_s$s.log 2>&1 \
            || { echo "$(date '+%F %T') no codes for seed $s: $(tail -n 1 $S/logs/codes_early_s$s.log)"; exit 1; }
    done
elif [ "$WHEN" = end ]; then
    while alive; do sleep 30; done
    grep -q "STAGE 326 pilot TRAINED" $S/logs/long_pilot_${TAG#s326}.log || { tail -n 4 $S/logs/long_pilot_${TAG#s326}.log; exit 1; }
else echo "early or end, not $WHEN"; exit 1; fi
[ "${NOREAD:-0}" = 1 ] && exit 0
PYTHONPATH=$D:out/regional_pilot_20261028/shim:. "$PY" $S/scorelong326.py pilot "$TAG" "$WHEN"
date

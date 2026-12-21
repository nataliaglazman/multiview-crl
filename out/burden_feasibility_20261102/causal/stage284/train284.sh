#!/bin/bash
# Stage 284's training on the PC (rules in causal/stage284/NOTES.md, written before the runs): stage 277's E8 command
# unchanged except the seed (stage 267's trainer copy, sha256 cee2a4d38d02; --backbone ae --cut-residual: E's encoder on
# the scan alone, no TailCode, no prediction term), 8 units, seeds 16-25, on the synthetic main bank. Each run goes to
# runs/NAME and its log to logs/NAME.log, as run_pc.sh's arms write them; a run whose log ends in DONE is skipped, and
# one already running is left alone. PARALLEL runs side by side (default 5), THREADS CPU threads each (default 3);
# DRY=1 prints the commands. Its own PID goes to causal/stage284/train.pid.
#   bash out/burden_feasibility_20261102/causal/stage284/train284.sh
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
WARM=$D/causal/stage267/warm.py
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
PARALLEL=${PARALLEL:-5} THREADS=${THREADS:-3} DRY=${DRY:-0}
want=cee2a4d38d02
got=$(sha256sum "$WARM" | cut -c1-12)
[ "$got" = "$want" ] || { echo "stage 267's warm.py is $got, not $want"; exit 1; }
BANK=$D/bank_causal_nofield_fixedpos
P=ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_codebatch_predict0
FLAGS=(--pool tail --t1key t1_04 --backbone ae --cut-residual --code-batches 500 --code-neighbours 31 --jitter 2
    --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0)
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS
mkdir -p "$D/logs" "$D/runs"
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
[ "$DRY" = 1 ] || echo $$ > "$D/causal/stage284/train.pid"

one() { # one UNITS SEED
    local units=$1 seed=$2 name
    name=${P}_c${units}_20k_s$seed
    local cmd=("$PY" "$WARM" "$BANK" "$D/runs/$name" cold 20000 2000 "${FLAGS[@]}" --content-units "$units"
        --seed "$seed")
    if [ "$DRY" = 1 ]; then echo "${cmd[*]}"; return; fi
    if grep -qE '^(TEST|DONE)' "$D/logs/$name.log" 2> /dev/null; then echo "skip $name (done)"; return; fi
    if pgrep -f -- "$D/runs/$name " > /dev/null; then echo "skip $name (running)"; return; fi
    rm -rf "${D:?}/runs/$name"
    while [ "$(jobs -rp | wc -l)" -ge "$PARALLEL" ]; do sleep 10; done
    echo "$(date +%H:%M) start $name"
    {
        echo "$(date '+%F %T') $name on $(hostname) ($gpu): stage 284, warm.py $got, ${cmd[*]:1}"
        "${cmd[@]}"
    } > "$D/logs/$name.log" 2>&1 &
}

names=()
for s in 16 17 18 19 20 21 22 23 24 25; do one 8 "$s"; names+=("${P}_c8_20k_s$s"); done
[ "$DRY" = 1 ] && exit 0
wait
for name in "${names[@]}"; do
    grep -qE '^(TEST|DONE)' "$D/logs/$name.log" 2> /dev/null || echo "NOT FINISHED: $name (see $D/logs/$name.log)"
done
echo "$(date +%H:%M) stage 284 training done"

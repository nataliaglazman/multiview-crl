#!/bin/bash
# Stage 301's gates C, S, R and G (rules in causal/stage301/NOTES.md), on the PC's GPU, one chain per command:
#   bash causal/stage301/test301.sh e    stage 296's E command (stage 277's E10)
#   bash causal/stage301/test301.sh r    stage 295's recipe command
# Short runs (300 steps, records every 100, code batches rebuilt every 50, resume.pt every 60) in
# causal/stage301/tests/CHAIN/; the verdicts go to tests/CHAIN.txt. A stop is SIGKILL to the wrapper and the trainer
# once the log shows the step-150 (and, for the second stop, step-250) line.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage301
CHAIN=${1:?usage: test301.sh e|r}
T=$S/tests/$CHAIN
PY=$HOME/miniconda3/envs/monai_env/bin/python
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:. PYTHONUNBUFFERED=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3
W267=$D/causal/stage267/warm.py
W301=$S/warm.py
W145=$D/causal/stage145/warm_1bf7c96.py
BANK=$D/bank_causal_nofield_fixedpos
[ "$(sha256sum $W267 | cut -c1-12)" = cee2a4d38d02 ] || { echo "stage 267's warm.py changed"; exit 1; }
[ "$(sha256sum $W145 | cut -c1-12)" = 69506dc92387 ] || { echo "stage 145's copy of the cluster's warm.py changed"; exit 1; }
[ -e "$T" ] && { echo "$T exists: move it before running the tests again"; exit 1; }
mkdir -p $T/runs $T/logs $T/aside
OUT=$S/tests/$CHAIN.txt
say() { echo "$*" | tee -a $OUT; }

case $CHAIN in
e) FLAGS=(--pool tail --t1key t1_04 --backbone ae --cut-residual --code-batches 50 --code-neighbours 31 --jitter 2
          --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 9 --seed 6
          --keep-checkpoints) ;;
r) FLAGS=(--pool tail --t1key t1_04 --code-batches 50 --code-neighbours 31 --residual --jitter 2 --rotate 3
          --patch-weight 0 --content-units 8 --contrastive-loss-type infonce --predict-weight 1 --seed 6) ;;
*) echo "chain e or r"; exit 1 ;;
esac

command_for() {  # NAME TRAINER [extra flags...]: the training command for a test run, in CMD
    local name=$1 trainer=$2
    shift 2
    CMD=("$PY" "$trainer" "$BANK" "$T/runs/$name" cold 300 100 "${FLAGS[@]}" "$@")
}

plain() {  # NAME TRAINER [extra flags...]: an unbroken run
    command_for "$@"
    local start=$SECONDS
    "${CMD[@]}" > $T/logs/$1.log 2>&1
    local status=$?
    say "$(date '+%F %T') $1: exit $status after $((SECONDS - start)) s, $(tail -1 $T/logs/$1.log)"
}

stopped() {  # NAME AT...: the resumable run through the wrapper, stopped once the log shows each AT step line
    local name=$1
    shift
    command_for "$name" "$W301" --resume-every 60
    for at in "$@"; do
        setsid bash $S/run_resumable.sh $T/logs/$name.log $T/runs/$name $T/aside -- "${CMD[@]}" >> $T/wrapper_$name.log 2>&1 &
        local wrapper=$! waited=0
        until grep -qE "^step +$at " $T/logs/$name.log 2> /dev/null; do
            sleep 0.2
            waited=$((waited + 1))
            if ! kill -0 $wrapper 2> /dev/null || [ $waited -gt 9000 ]; then say "$name: no step $at line"; return 1; fi
        done
        kill -9 -- -$wrapper 2> /dev/null || kill -9 $wrapper $(pgrep -P $wrapper)
        pkill -9 -f -- "$T/runs/$name " 2> /dev/null
        sleep 2
        if pgrep -f -- "$T/runs/$name " > /dev/null; then say "$name: a process survived the stop"; return 1; fi
        local saved
        saved=$("$PY" $S/resume301.py step $T/runs/$name)
        say "$(date '+%F %T') $name: stopped after the step-$at line; resume.pt holds step $saved"
        if [ "$name" = ekill ] && [ "$at" = 150 ]; then  # gate G's partial run: a copy with a stand-in GPU name
            cp -r $T/runs/ekill $T/runs/eg && cp $T/logs/ekill.log $T/logs/eg.log
            "$PY" - "$T/runs/eg/resume.pt" "$T/runs/eg" << 'EOF'
import sys, torch
path, out = sys.argv[1], sys.argv[2]
state = torch.load(path, map_location="cpu", weights_only=False)
state["args"]["out"], state["gpu"] = out, "Stand-in GPU"
torch.save(state, path)
EOF
        fi
    done
    local start=$SECONDS
    bash $S/run_resumable.sh $T/logs/$name.log $T/runs/$name $T/aside -- "${CMD[@]}" >> $T/wrapper_$name.log 2>&1
    local status=$?
    say "$(date '+%F %T') $name: continued, exit $status after $((SECONDS - start)) s, $(tail -1 $T/logs/$name.log)"
    say "   $(grep -c '^resumed at step' $T/logs/$name.log) resume line(s): $(grep '^resumed at step' $T/logs/$name.log | cut -c1-150 | tr '\n' ' ')"
}

verdict() {  # GATE A B
    say "== gate $1: $2 against $3"
    "$PY" $S/compare301.py $T/runs/$2 $T/logs/$2.log $T/runs/$3 $T/logs/$3.log 2>&1 | tee -a $OUT
}

say "stage 301 tests, chain $CHAIN, $(date '+%F %T'), $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
say "trainers: 301 $(sha256sum $W301 | cut -c1-12), 267 $(sha256sum $W267 | cut -c1-12), 145 $(sha256sum $W145 | cut -c1-12)"
if [ $CHAIN = e ]; then
    plain e267 $W267
    plain e301off $W301
    verdict C e267 e301off
    plain e301on $W301 --resume-every 60
    verdict S e301off e301on
    stopped ekill 150
    verdict R ekill e301on
    stopped ekill2 150 250
    verdict R2 ekill2 e301on
    # gate G: the copy whose resume.pt names a stand-in GPU must be refused, moved aside and trained from step 0
    command_for eg "$W301" --resume-every 60
    bash $S/run_resumable.sh $T/logs/eg.log $T/runs/eg $T/aside -- "${CMD[@]}" >> $T/wrapper_eg.log 2>&1
    say "$(date '+%F %T') eg: exit $?; wrapper: $(grep -E 'moved to|continuing' $T/wrapper_eg.log | cut -c1-220 | tr '\n' ' ')"
    say "   refused in the aside log: $(grep -h '^resume refused' $T/aside/eg_*/eg.log 2> /dev/null | cut -c1-200)"
    verdict G eg e301on
else
    plain r145 $W145
    plain r267 $W267
    verdict C145 r145 r267
    plain r301off $W301
    verdict C r267 r301off
    plain r301on $W301 --resume-every 60
    verdict S r301off r301on
    stopped rkill 150
    verdict R rkill r301on
fi
say "$(date '+%F %T') chain $CHAIN finished"

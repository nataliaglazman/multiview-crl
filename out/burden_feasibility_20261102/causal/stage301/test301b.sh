#!/bin/bash
# Stage 301's gates, second run (amendment 1 in causal/stage301/NOTES.md), on the PC's GPU:
#   bash causal/stage301/test301b.sh e   E command under det301.py, 100 steps: gates C, S, R, R2 and G
#   bash causal/stage301/test301b.sh r   recipe command as it runs: gate R against the first run's r301on, gate C145
# Runs in causal/stage301/tests2/CHAIN/, verdicts in tests2/CHAIN.txt. A stop is SIGKILL to the wrapper and the
# trainer once the log shows the step line named.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage301
CHAIN=${1:?usage: test301b.sh e|r}
T=$S/tests2/$CHAIN
PY=$HOME/miniconda3/envs/monai_env/bin/python
export PY PYTHONPATH=$D:out/regional_pilot_20261028/shim:. PYTHONUNBUFFERED=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3
W267=$D/causal/stage267/warm.py
W301=$S/warm.py
BANK=$D/bank_causal_nofield_fixedpos
[ "$(sha256sum $W267 | cut -c1-12)" = cee2a4d38d02 ] || { echo "stage 267's warm.py changed"; exit 1; }
[ -e "$T" ] && { echo "$T exists: move it before running the tests again"; exit 1; }
mkdir -p $T/runs $T/logs $T/aside
OUT=$S/tests2/$CHAIN.txt
say() { echo "$*" | tee -a $OUT; }

case $CHAIN in
e) STEPS=100 EVERY=50 RESUME=30 LAUNCH=("$PY" $S/det301.py)
   FLAGS=(--pool tail --t1key t1_04 --backbone ae --cut-residual --code-batches 25 --code-neighbours 31 --jitter 2
          --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 9 --seed 6
          --keep-checkpoints) ;;
r) STEPS=300 EVERY=100 RESUME=60 LAUNCH=("$PY")
   FLAGS=(--pool tail --t1key t1_04 --code-batches 50 --code-neighbours 31 --residual --jitter 2 --rotate 3
          --patch-weight 0 --content-units 8 --contrastive-loss-type infonce --predict-weight 1 --seed 6) ;;
*) echo "chain e or r"; exit 1 ;;
esac

command_for() {  # NAME TRAINER [extra flags...]: the training command for a test run, in CMD
    local name=$1 trainer=$2
    shift 2
    CMD=("${LAUNCH[@]}" "$trainer" "$BANK" "$T/runs/$name" cold $STEPS $EVERY "${FLAGS[@]}" "$@")
}

plain() {  # NAME TRAINER [extra flags...]: an unbroken run
    command_for "$@"
    local start=$SECONDS
    "${CMD[@]}" > $T/logs/$1.log 2>&1
    local status=$?
    say "$(date '+%F %T') $1: exit $status after $((SECONDS - start)) s, $(tail -1 $T/logs/$1.log)"
}

halt() {  # NAME WRAPPER_PID: SIGKILL to the wrapper's group and to anything still running the run
    kill -9 -- -$2 2> /dev/null || kill -9 $2 $(pgrep -P $2) 2> /dev/null
    pkill -9 -f -- "$T/runs/$1 " 2> /dev/null
    sleep 2
    if pgrep -f -- "$T/runs/$1 " > /dev/null; then say "$1: a process survived the stop"; exit 1; fi
}

wait_line() {  # NAME PATTERN WRAPPER_PID: wait until the run's log has a line matching PATTERN
    local waited=0
    until grep -qE "$2" $T/logs/$1.log 2> /dev/null; do
        sleep 0.2
        waited=$((waited + 1))
        if ! kill -0 $3 2> /dev/null || [ $waited -gt 18000 ]; then say "$1: no line matching $2"; exit 1; fi
    done
}

stopped() {  # NAME AT...: the resumable run through the wrapper, stopped once the log shows each AT step line
    local name=$1
    shift
    command_for "$name" "$W301" --resume-every $RESUME
    for at in "$@"; do
        setsid bash $S/run_resumable.sh $T/logs/$name.log $T/runs/$name $T/aside -- "${CMD[@]}" >> $T/wrapper_$name.log 2>&1 &
        local wrapper=$!
        wait_line $name "^step +$at " $wrapper
        halt $name $wrapper
        say "$(date '+%F %T') $name: stopped after the step-$at line; resume.pt holds step $("$PY" $S/resume301.py step $T/runs/$name)"
        if [ "$name" = ekill ]; then  # gate G's partial run: a copy whose resume.pt names a stand-in GPU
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
    say "   resume lines: $(grep '^resumed at step' $T/logs/$name.log | cut -c1-170 | tr '\n' ' ')"
    say "   wrapper: $(grep -v '^ ' $T/wrapper_$name.log | cut -c1-170 | tr '\n' ' ')"
}

verdict() {  # GATE RUN_A LOG_A RUN_B LOG_B
    say "== gate $1: $(basename $2) against $(basename $4)"
    "$PY" $S/compare301.py $2 $3 $4 $5 2>&1 | tee -a $OUT
}

say "stage 301 tests (second run), chain $CHAIN, $(date '+%F %T'), $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
say "trainers: 301 $(sha256sum $W301 | cut -c1-12), 267 $(sha256sum $W267 | cut -c1-12); launcher: ${LAUNCH[*]}"
R1=$S/tests/r  # the first run's recipe runs
if [ $CHAIN = e ]; then
    plain e267 $W267
    plain e301off $W301
    verdict C $T/runs/e267 $T/logs/e267.log $T/runs/e301off $T/logs/e301off.log
    plain e301on $W301 --resume-every $RESUME
    verdict S $T/runs/e301off $T/logs/e301off.log $T/runs/e301on $T/logs/e301on.log
    stopped ekill 76
    verdict R $T/runs/ekill $T/logs/ekill.log $T/runs/e301on $T/logs/e301on.log
    stopped ekill2 50 76
    verdict R2 $T/runs/ekill2 $T/logs/ekill2.log $T/runs/e301on $T/logs/e301on.log
    # gate G: the trainer refuses the stand-in copy; the wrapper moves it aside and starts it from step 0
    command_for eg "$W301" --resume-every $RESUME
    "${CMD[@]}" > $T/eg_direct.log 2>&1
    say "== gate G: the trainer on the stand-in copy: exit $?, $(grep -m1 '^resume refused' $T/eg_direct.log | cut -c1-200)"
    setsid bash $S/run_resumable.sh $T/logs/eg.log $T/runs/eg $T/aside -- "${CMD[@]}" >> $T/wrapper_eg.log 2>&1 &
    wrapper=$!
    waited=0
    until grep -q "moved to" $T/wrapper_eg.log 2> /dev/null; do  # the copied log has a step-0 line of its own
        sleep 0.2
        waited=$((waited + 1))
        if ! kill -0 $wrapper 2> /dev/null || [ $waited -gt 6000 ]; then say "eg: the wrapper did not move the run aside"; break; fi
    done
    wait_line eg "^step +0 " $wrapper
    halt eg $wrapper
    say "   the wrapper: $(grep -v '^ ' $T/wrapper_eg.log | cut -c1-200 | tr '\n' ' ')"
    say "   the aside log's refusal: $(grep -h '^resume refused' $T/aside/eg_*/eg.log 2> /dev/null | cut -c1-200)"
    say "   the new log starts at step 0 with no resume line: $(grep -c '^resumed at step' $T/logs/eg.log) resume lines, first step line: $(grep -m1 -E '^step ' $T/logs/eg.log | cut -c1-60)"
else
    stopped rkill 150
    verdict R $T/runs/rkill $T/logs/rkill.log $R1/runs/r301on $R1/logs/r301on.log
    mkdir -p $S/tests/orig
    cp $D/causal/stage145/warm_1bf7c96.py $S/tests/orig/warm.py
    ln -sfn ../../../../reference $S/tests/orig/reference
    if [ "$(sha256sum $S/tests/orig/warm.py | cut -c1-12)" = 69506dc92387 ] && [ -e $S/tests/orig/reference/flags.txt ]; then
        plain r145 $S/tests/orig/warm.py
        verdict C145 $T/runs/r145 $T/logs/r145.log $R1/runs/r267 $R1/logs/r267.log
    else
        say "the copy of the cluster's warm.py or its reference/ link is not right"
    fi
fi
say "$(date '+%F %T') chain $CHAIN finished"

#!/bin/bash
# Left-right pilot inside one Run:ai V100 (RULES.md): networks side by side, two CPU threads each, then each one's curve and exports.
#   bash out/burden_feasibility_20261102/STAGE/job_train.sh JOB ARM:SEED...
# A pod that Run:ai moves goes on from each run's last save. The minutes on the GPU are counted over all starts; at LIMIT the job ends itself.
# Always exits 0; the last line says how it ended. PILOT_* shorten a test on made-up scans; no job sets them.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102 STAGE=${PILOT_STAGE:-stage393}
A=$D/adni O=$D/adni/$STAGE H=$D/$STAGE CUTS=$D/adni/stage330/boxes BANK=$D/adni/bank_n4_192
STEPS=${PILOT_STEPS:-20000} EVERY=${PILOT_EVERY:-5000} REBUILD=${PILOT_REBUILD:-500} SAVE=${PILOT_SAVE:-1000} CHECK=${PILOT_CHECK:-5}
JOB=${1:?usage: job_train.sh four|two ARM:SEED...}; shift
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
case "$JOB" in four) LIMIT=270 ;; two) LIMIT=150 ;; *) stop "unknown job $JOB" ;; esac  # GPU minutes: 7 hours in all, every start counted
for x in "$@"; do case "$x" in usual:42 | usual:1 | usual:2 | leftright:42 | leftright:1 | leftright:2) ;; *) stop "unknown run $x" ;; esac; done
for pair in $STAGE/sides.py:813f4f53a596 stage330/window330.py:4ae52d88c660 stage330/curve330.py:4159b12bc8f7 stage301/warm.py:74919e5963e4 stage301/run_resumable.sh:66e1cef73170 stage301/resume301.py:da1d4f253b04; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=$D/stage301:$D/stage90:$D:out/regional_pilot_20261028/shim:.
B=$O/boxes_$JOB K=$O/startcheck_$JOB
mkdir -p "$O"/{logs,exports,curves} "$B" "$K" "$A"/{runs,logs,preempted}
FLAGS=(--pool tail --t1key t1 --real --jitter 3 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 32
    --code-batches "$REBUILD" --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual)
CLOCK=$O/gpu_minutes_$JOB
minutes() { cat "$CLOCK" 2> /dev/null || echo 0; }
[ "$(minutes)" -lt "$LIMIT" ] || stop "the limit of $LIMIT GPU minutes is used up; ask before going on"
gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | head -n 1)
echo "$(date '+%F %T') START $STAGE, job $JOB, $* on $(hostname); gpu $gpu; $(minutes) GPU minutes before"
main=$$
(while sleep 60; do
    echo $(($(minutes) + 1)) > "$CLOCK.new" && mv "$CLOCK.new" "$CLOCK"
    echo "$(date '+%F %T'), $JOB, $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader 2>&1 | head -n 1)" >> "$O/logs/gpu_$JOB.csv"
    [ "$(minutes)" -lt "$LIMIT" ] || { touch "$O/LIMIT_$JOB"; pkill -f "sides.py train "; }
    kill -0 $main 2> /dev/null || exit
done) &
counter=$!
trap 'kill $counter 2> /dev/null' EXIT
cuts=()

good_export() {  # FILE STEP
    [ -f "$1" ] && PYTHONPATH='' python -c "import json, sys, numpy as np
d = np.load(sys.argv[1]); m = json.loads(str(d['meta']))
sys.exit(not (m['step'] == int(sys.argv[2]) and d['code_train'].shape[2] == 64 and np.isfinite(d['code_test']).all()))" "$1" "$2" 2> /dev/null
}

one() {  # ARM:SEED
    local arm=${1%%:*} seed=${1##*:} run log tries=0 low t k
    run=adni_n4_192_F16_g09_sides_${arm}_codebatch_predict0_c32_20k_j3_aeenc_scanonly_s$seed log=$A/logs/$run.log
    [ -e "$O/DONE_${arm}_s$seed" ] && { echo "$1: done before this start"; return 0; }
    until grep -qax DONE "$log" 2> /dev/null && [ -e "$A/runs/$run/report.json" ]; do
        [ -e "$O/LIMIT_$JOB" ] && { echo "$1: stopped at the limit"; return 1; }
        [ $tries -ge 2 ] && { echo "$1: the trainer stopped twice: $(tail -n 1 "$log" | cut -c1-200)"; return 1; }
        tries=$((tries + 1))
        HEADER="$(date '+%F %T') $run on $(hostname) ($gpu): sides.py train $arm, stage301/warm.py $BANK cold $STEPS $EVERY ${FLAGS[*]} --seed $seed" PY=python \
            bash "$D/stage301/run_resumable.sh" "$log" "$A/runs/$run" "$A/preempted" -- \
            python "$H/sides.py" train "$arm" "$CUTS" "$B" "$A/bank_n4_96" "$BANK" "$A/runs/$run" cold "$STEPS" "$EVERY" "${FLAGS[@]}" --seed "$seed" --resume-every "$SAVE"
    done
    grep -qa "^arm F16 region g09 sides $arm: .* gate M passes .* the right side is the flipped scan on 16 people; .* two sides" "$log" || { echo "$1: no line of the checks in its log"; return 1; }
    low=$(python "$D/stage330/curve330.py" "$A/runs/$run/report.json" "$log" F16 g09 "$seed" "$STEPS" "$EVERY" "$O/curves/${arm}_s$seed.json") || { echo "$1: no complete curve"; return 1; }
    for t in "last $STEPS" "lowest $low"; do
        k=${t##* } t=${t%% *}
        good_export "$O/exports/${arm}_s${seed}_$t.npz" "$k" && continue
        python "$H/sides.py" export "$CUTS" "$B" "$O/exports/${arm}_s${seed}_$t.npz" "$A/runs/$run" "$k" >> "$O/logs/export_${arm}_s$seed.log" 2>&1
        good_export "$O/exports/${arm}_s${seed}_$t.npz" "$k" || { echo "$1: the export of step $k failed: $(tail -n 1 "$O/logs/export_${arm}_s$seed.log" | cut -c1-200)"; return 1; }
    done
    echo "$low" > "$O/DONE_${arm}_s$seed"
    echo "$(date '+%F %T') $1: done, lowest held-out loss at step $low"
}

if [ ! -e "$K/PASSED" ]; then  # the right side's boxes, then the short check: volumes left and right, nothing empty, a few steps of both arms with a finite loss
    for s in train val test; do for v in t1 flair; do
        [ -s "$CUTS/GEO16_g09_${s}_$v.npy" ] || stop "stage 330's left box of $s $v is gone"
        python "$H/sides.py" cut "$B" "$BANK" "$s" "$v" > "$O/logs/cut_${JOB}_${s}_$v.log" 2>&1 &
        cuts[${#cuts[@]}]=$!
    done; done
    for p in "${cuts[@]}"; do wait "$p" || stop "a cut failed: $(tail -qn 1 "$O/logs/cut_${JOB}"_*.log | grep -v '^CUT' | head -n 1 | cut -c1-200)"; done
    python "$H/sides.py" numbers "$CUTS" "$B" "$BANK" "$K/numbers.json" > "$O/logs/numbers_$JOB.log" 2>&1 && grep -q '^NUMBERS PASS' "$O/logs/numbers_$JOB.log" || stop "start check, volumes: $(tail -n 1 "$O/logs/numbers_$JOB.log" | cut -c1-300)"
    checks=()
    for arm in usual leftright; do
        rm -rf "$K/check_F16_g09_sides_${arm}_steps"
        python "$H/sides.py" train "$arm" "$CUTS" "$B" "$A/bank_n4_96" "$BANK" "$K/check_F16_g09_sides_${arm}_steps" cold "$CHECK" "$CHECK" "${FLAGS[@]}" --seed 42 > "$O/logs/startcheck_${JOB}_$arm.log" 2>&1 &
        checks+=($!)
    done
    for p in "${checks[@]}"; do wait "$p" || stop "start check, $CHECK steps: $(tail -qn 1 "$O/logs/startcheck_${JOB}"_*.log | head -n 2 | tr '\n' ' ' | cut -c1-300)"; done
    python - "$K" "$CHECK" <<'END' > "$K/steps.txt" 2>&1 || stop "start check: $(tail -n 1 "$K/steps.txt" | cut -c1-200)"
import json, math, sys, torch
k, n = sys.argv[1], int(sys.argv[2])
for arm in ("usual", "leftright"):
    f = f"{k}/check_F16_g09_sides_{arm}_steps"
    loss = [h["heldout"]["heldout_loss"] for h in json.load(open(f"{f}/report.json"))["history"]]
    w = torch.load(f"{f}/model.pt", map_location="cpu")["model"]
    if len(loss) != 2 or not all(map(math.isfinite, loss)) or loss[0] == loss[1] or not all(torch.isfinite(v).all() for v in w.values()):
        sys.exit(f"{arm}: held-out losses {loss}, or weights that are not finite")
    print(arm, "held-out loss before and after", n, "steps:", [round(x, 3) for x in loss])
END
    [ "$(grep -h '^start weights' "$O/logs/startcheck_${JOB}"_*.log | wc -l)" = 2 ] && [ "$(grep -h '^start weights' "$O/logs/startcheck_${JOB}"_*.log | sort -u | wc -l)" = 1 ] || stop "start check: the two arms do not start from the same weights"
    rm -rf "$K"/check_*; touch "$K/PASSED"
    echo "$(date '+%F %T') start check passes: $(tr '\n' ';' < "$K/steps.txt") right / left volume $(python -c "import json; d = json.load(open('$K/numbers.json')); print(min(v['right / left'] for v in d.values()), 'to', max(v['right / left'] for v in d.values()), '; empty', sum(v['empty'] for v in d.values()))")"
fi

declare -A pid
for x in "$@"; do one "$x" & pid[$x]=$!; done
failed=""
for x in "$@"; do wait "${pid[$x]}" || failed="$failed $x"; done
[ -z "$failed" ] || stop "job $JOB:$failed$([ -e "$O/LIMIT_$JOB" ] && echo "; the limit of $LIMIT GPU minutes was reached, the last saves are kept")"
echo "$(date '+%F %T') JOB DONE training $JOB: $*; $(minutes) GPU minutes in all"

#!/bin/bash
# Stage 350 (rules: causal/stage350/NOTES.md) inside one Run:ai V100: stage 288's 32-unit whole-brain network with new seeds, one after another.
#   bash out/burden_feasibility_20261102/stage350/job_train.sh JOB SEED...        JOB: a or b
# First the start-up check: seed 42's first 500 steps against stage 288's own log; if it fails nothing is trained. Then per seed the run, its
# curve and stopping point, and its codes there. A pod that starts again keeps finished seeds and begins the unfinished one again from step 0
# (its partial run is moved to preempted/). Writes adni/stage350/ only; stage 288's runs are only read. Always exits 0 (Run:ai would start the
# pod again without a word); the last line says how it ended. S350_* shorten a test on made-up scans; no job sets them.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102
A=${S350_ADNI:-$D/adni} BANK=${S350_BANK:-$D/adni/bank_n4_96}
STEPS=${S350_STEPS:-20000} EVERY=${S350_EVERY:-2000} REBUILD=${S350_REBUILD:-500} PAUSE=${S350_PAUSE:-30}
H=$D/stage350 O=$A/stage350
JOB=${1:?usage: job_train.sh JOB SEED...}
shift
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
for s in "$@"; do case " 3 4 5 6 7 8 9 10 11 12 13 14 15 " in *" $s "*) ;; *) stop "unsupported seed $s" ;; esac; done
for pair in stage350/net350.py:b5cd8bb519e8 stage350/rules350.md:c9d37cedde10 stage305/region305.py:502d51356a57 stage267/warm.py:cee2a4d38d02 \
    stage228/warm.py:9a37181e57fe stage228/export228.py:e39d2e2c8bc3 stage90/adni_width.py:04369a9e05ec; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 THREADS=8 PYTHONWARNINGS=ignore
SHIM=out/regional_pilot_20261028/shim:.
TRAIN_PATH=$D/stage267:$D/stage305:$D/stage90:$D:$SHIM
mkdir -p "$O"/{runs,logs,ckpt,exports,curves,repeat,preempted}
NAME=codebatch_predict0_c32
OLD=adni_n4_96_${NAME}_20k_j3_aeenc_scanonly_s42      # stage 288's run, read only
FLAGS=(--pool tail --t1key t1 --real --jitter 3 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce
    --predict-weight 0 --content-units 32 --code-batches "$REBUILD" --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual)
gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | head -n 1)
echo "$(date '+%F %T') START stage 350 job $JOB, seeds $* on $(hostname); gpu $gpu; rules sha256 $(sha256sum "$H/rules350.md" | cut -c1-64)"

trained() { grep -qax DONE "$1" 2> /dev/null && [ -e "$2/report.json" ]; }
aside() {  # what an unfinished run left is kept, not deleted
    local p f
    p=$O/preempted/$1_$(date +%m%d_%H%M%S)
    for f in "$O/runs/$1" "$O/logs/$1.log"; do [ -e "$f" ] && mkdir -p "$p" && mv "$f" "$p/"; done
    return 0
}

if ! grep -qs '"bad": \[\]' "$O/repeat/$JOB.json"; then
    r=repeat_${JOB}_${NAME}_500_s42
    aside "$r"
    PYTHONPATH=$TRAIN_PATH python "$H/net350.py" train "$BANK" "$O/runs/$r" cold 500 500 "${FLAGS[@]}" --seed 42 > "$O/logs/$r.log" 2>&1
    trained "$O/logs/$r.log" "$O/runs/$r" || stop "the start-up check did not finish: $(tail -n 1 "$O/logs/$r.log" | cut -c1-160)"
    python "$H/net350.py" repeat "$A/logs/$OLD.log" "$A/runs/$OLD/report.json" "$O/logs/$r.log" "$O/runs/$r/report.json" "$O/repeat/$JOB.json" \
        || stop "the start-up check does not match stage 288's run; nothing was trained"
fi
echo "$(date '+%F %T') start-up check passed"

good_export() {  # FILE STEP: the file loads, holds 32 units a scan and records that step
    [ -f "$1" ] && PYTHONPATH='' python -c "import json, sys, numpy as np
d = np.load(sys.argv[1]); m = json.loads(str(d['meta']))
sys.exit(not (m['step'] == int(sys.argv[2]) and d['code_train'].shape[2] == 32 and np.isfinite(d['code_test']).all()))" "$1" "$2" 2> /dev/null
}

one() {  # SEED
    local s=$1 run tries=0 at name
    run=adni_n4_96_${NAME}_20k_j3_aeenc_scanonly_s$s
    [ -e "$O/DONE_s$s" ] && { echo "seed $s: done before this start"; return 0; }
    until trained "$O/logs/$run.log" "$O/runs/$run"; do
        [ $tries -ge 2 ] && { echo "seed $s: the trainer stopped twice: $(tail -n 1 "$O/logs/$run.log" | cut -c1-160)"; return 1; }
        [ $tries -gt 0 ] && sleep "$PAUSE"
        tries=$((tries + 1))
        aside "$run"
        echo "$(date '+%F %T') $run on $(hostname) ($gpu): net350.py train, stage267/warm.py $BANK cold $STEPS $EVERY ${FLAGS[*]} --seed $s" > "$O/logs/$run.log"
        echo "$(date '+%F %T') seed $s: training"
        PYTHONPATH=$TRAIN_PATH python "$H/net350.py" train "$BANK" "$O/runs/$run" cold "$STEPS" "$EVERY" "${FLAGS[@]}" --seed "$s" >> "$O/logs/$run.log" 2>&1
    done
    grep -qa '^input: the scan alone' "$O/logs/$run.log" || { echo "seed $s: no scan-only line in its log"; return 1; }
    at=$(python "$H/net350.py" curve "$A/runs/$OLD/report.json" "$O/runs/$run/report.json" "$O/logs/$run.log" "$s" "$STEPS" "$EVERY" "$O/curves/s$s.json") \
        || { echo "seed $s: no complete validation curve"; return 1; }
    name=${run}_step$(printf %05d "$at")
    if ! good_export "$O/exports/$name.npz" "$at"; then
        rm -f "$O/exports/$name.npz"
        mkdir -p "$O/ckpt/$name"
        cp "$O/runs/$run/report.json" "$O/ckpt/$name/report.json"
        ln -sfn "$(realpath "$O/runs/$run")/model_$(printf %05d "$at").pt" "$O/ckpt/$name/model.pt"
        PYTHONPATH=$D/stage228:$D/stage90:$D:$SHIM python "$D/stage228/export228.py" "$O/exports" "$O/ckpt/$name" >> "$O/logs/export_s$s.log" 2>&1
        good_export "$O/exports/$name.npz" "$at" || { echo "seed $s: no good export at step $at"; return 1; }
    fi
    echo "$at" > "$O/DONE_s$s"
    echo "$(date '+%F %T') seed $s: done, stopping point $at"
}

failed=""
for s in "$@"; do one "$s" || failed="$failed $s"; done
[ -z "$failed" ] || stop "job $JOB, seeds$failed"
echo "$(date '+%F %T') JOB DONE job $JOB, seeds $*"

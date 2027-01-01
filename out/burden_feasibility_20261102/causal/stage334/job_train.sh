#!/bin/bash
# Stage 334 (rules: causal/stage334/NOTES.md) inside one Run:ai V100: one seed of arm H (shifts of up to .75 voxels, 1.5 mm) or Z (no
# shifts), otherwise stage 333's arm S on the whole 2 mm scan.
#   bash out/burden_feasibility_20261102/stage334/job_train.sh H|Z SEED
# First gate P's repeat of the first 500 steps of S's own run of that seed, then the run (stage 301's trainer, saved every 1,000 steps: a
# pod that starts again goes on from there), its curve and stopping point, and its codes at the stop and at step 20,000. Stage 333's
# job_train.sh, adapted. Always exits 0 (Run:ai would start the pod again without a word); the last line says how it ended.
# S334_* shorten or redirect a test on made-up scans; no job sets them.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102
A=${S334_ADNI:-$D/adni} BANK=${S334_BANK:-$D/adni/bank_n4_96}
STEPS=${S334_STEPS:-20000} EVERY=${S334_EVERY:-2000} SAVE=${S334_SAVE:-1000} REBUILD=${S334_REBUILD:-500}
PAUSE=${S334_PAUSE:-30}
H=$D/stage334 O=$A/stage334
ARM=${1:?usage: job_train.sh H|Z SEED} SEED=${2:?usage: job_train.sh H|Z SEED}
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
case "$ARM" in H) SHIFT=0.75 NAME=j0p75 SAID=0.75 ;; Z) SHIFT=0 NAME=j0 SAID=0.0 ;; *) stop "unsupported arm $ARM" ;; esac
case " 42 1 2 " in *" $SEED "*) ;; *) stop "unsupported seed $SEED" ;; esac
for pair in stage334/whole334.py:abec483d460c stage333/whole333.py:6d8974e37ec5 stage305/region305.py:502d51356a57 stage301/warm.py:74919e5963e4 \
    stage301/run_resumable.sh:66e1cef73170 stage301/resume301.py:da1d4f253b04 stage228/warm.py:9a37181e57fe stage228/export228.py:e39d2e2c8bc3; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONWARNINGS=ignore
SHIM=out/regional_pilot_20261028/shim:.
TRAIN_PATH=$D/stage301:$D/stage305:$D/stage90:$D:$SHIM:$D/stage333
mkdir -p "$O"/{logs,ckpt,exports,curves,repeat} "$A"/{runs,logs,preempted}
E=codebatch_predict0_c512
OLD=adni_n4_96_${E}_20k_j1p5_aeenc_scanonly_s$SEED     # S's own run (stage 333)
RUN=adni_n4_96_${E}_20k_${NAME}_aeenc_scanonly_s$SEED
COMMON=(--pool tail --t1key t1 --real --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 512
    --code-batches "$REBUILD" --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual --seed "$SEED")
gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | head -n 1)
echo "$(date '+%F %T') START stage 334, arm $ARM, seed $SEED on $(hostname); gpu $gpu"
[ -e "$O/DONE_${ARM}_s$SEED" ] && { echo "$(date '+%F %T') JOB DONE arm $ARM seed $SEED (done before this start)"; exit 0; }

trained() { grep -qax DONE "$1" 2> /dev/null && [ -e "$2/report.json" ]; }

# Gate P's repeat: S's shifts, 500 steps. Each job has its own, so two jobs of one seed do not write to one folder.
again=$O/repeat/${ARM}_${OLD/_20k_/_500_} againlog=$O/logs/repeat_${ARM}_s$SEED.log
if ! trained "$againlog" "$again"; then
    rm -rf "$again"
    PYTHONPATH=$TRAIN_PATH python "$H/whole334.py" train "$BANK" "$again" cold 500 500 "${COMMON[@]}" --jitter 1.5 > "$againlog" 2>&1
    trained "$againlog" "$again" || stop "arm $ARM seed $SEED: the repeat of S's first steps did not finish: $(tail -n 1 "$againlog" | cut -c1-160)"
fi
echo "$(date '+%F %T') the repeat of S's first 500 steps is done"

tries=0 status=0
until trained "$A/logs/$RUN.log" "$A/runs/$RUN"; do
    [ $tries -ge 2 ] && stop "arm $ARM seed $SEED: the trainer stopped twice (last status $status)"
    [ $tries -gt 0 ] && sleep "$PAUSE"
    tries=$((tries + 1))
    HEADER="$(date '+%F %T') $RUN on $(hostname) ($gpu): whole334.py train, stage301/warm.py $BANK cold $STEPS $EVERY ${COMMON[*]} --jitter $SHIFT --resume-every $SAVE" \
        PYTHONPATH=$TRAIN_PATH PY=python \
        bash "$D/stage301/run_resumable.sh" "$A/logs/$RUN.log" "$A/runs/$RUN" "$A/preempted" -- \
        python "$H/whole334.py" train "$BANK" "$A/runs/$RUN" cold "$STEPS" "$EVERY" "${COMMON[@]}" --jitter "$SHIFT" --resume-every "$SAVE"
    status=$?
done
grep -qaF "shifts of up to $SAID voxels" "$A/logs/$RUN.log" || stop "arm $ARM seed $SEED: no line on the scans and shifts in its log"
grep -qa '^input: the scan alone' "$A/logs/$RUN.log" || stop "arm $ARM seed $SEED: no scan-only line in its log"
export PYTHONPATH=$D/stage333
python "$H/whole334.py" repeat "$A/logs/$OLD.log" "$A/runs/$OLD/report.json" "$againlog" "$A/logs/$RUN.log" "$A/runs/$RUN/report.json" "$O/repeat_${ARM}_s$SEED.json" \
    || stop "arm $ARM seed $SEED: gate P's numbers cannot be read"
stop_at=$(python "$H/whole334.py" curve "$ARM" "$A/runs/$RUN/report.json" "$A/logs/$RUN.log" "$SEED" "$STEPS" "$EVERY" "$O/curves/${ARM}_s$SEED.json") \
    || stop "arm $ARM seed $SEED: no complete validation curve"
echo "$(date '+%F %T') trained; stopping point $stop_at"

good_export() {  # FILE STEP: the file loads, holds 512 units a scan and records that step
    [ -f "$1" ] && PYTHONPATH='' python -c "import json, sys, numpy as np
d = np.load(sys.argv[1]); m = json.loads(str(d['meta']))
sys.exit(not (m['step'] == int(sys.argv[2]) and d['code_train'].shape[2] == 512 and np.isfinite(d['code_test']).all()))" "$1" "$2" 2> /dev/null
}
for step in $(printf '%s\n' "$stop_at" "$STEPS" | sort -nu); do  # as stage 333 exported S's checkpoints
    name=${RUN}_step$(printf %05d "$step")
    good_export "$O/exports/$name.npz" "$step" && continue
    rm -f "$O/exports/$name.npz"
    mkdir -p "$O/ckpt/$name"
    cp "$A/runs/$RUN/report.json" "$O/ckpt/$name/report.json"
    ln -sfn "$(realpath "$A/runs/$RUN")/model_$(printf %05d "$step").pt" "$O/ckpt/$name/model.pt"
    PYTHONPATH=$D/stage228:$D/stage90:$D:$SHIM python "$D/stage228/export228.py" "$O/exports" "$O/ckpt/$name" >> "$O/logs/export_${ARM}_s$SEED.log" 2>&1
    good_export "$O/exports/$name.npz" "$step" || stop "arm $ARM seed $SEED: no good export at step $step"
done
echo "$stop_at" > "$O/DONE_${ARM}_s$SEED"
echo "$(date '+%F %T') JOB DONE arm $ARM seed $SEED"

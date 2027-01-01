#!/bin/bash
# Stage 333 (rules: causal/stage333/NOTES.md) inside one Run:ai V100: one seed of arm S, R's recipe on the whole 2 mm scan with random
# shifts of 1.5 voxels (3 mm) instead of 3 (6 mm).
#   bash out/burden_feasibility_20261102/stage333/job_train.sh SEED
# First gate P's repeat of the first 500 steps of R's own run of that seed, then the run (stage 301's trainer, saved every 1,000 steps: a
# pod that starts again goes on from there), its curve and stopping point, and its codes at the stop and at step 20,000. Stage 330's
# job_shift.sh, adapted. Always exits 0 (Run:ai would start the pod again without a word); the last line says how it ended.
# S333_* shorten or redirect a test on made-up scans; no job sets them.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102
A=${S333_ADNI:-$D/adni} BANK=${S333_BANK:-$D/adni/bank_n4_96}
STEPS=${S333_STEPS:-20000} EVERY=${S333_EVERY:-2000} SAVE=${S333_SAVE:-1000} REBUILD=${S333_REBUILD:-500}
PAUSE=${S333_PAUSE:-30}
H=$D/stage333 O=$A/stage333
SEED=${1:?usage: job_train.sh SEED}
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
case " 42 1 2 " in *" $SEED "*) ;; *) stop "unsupported seed $SEED" ;; esac
for pair in stage333/whole333.py:6d8974e37ec5 stage305/region305.py:502d51356a57 stage301/warm.py:74919e5963e4 \
    stage301/run_resumable.sh:66e1cef73170 stage301/resume301.py:da1d4f253b04 stage228/warm.py:9a37181e57fe stage228/export228.py:e39d2e2c8bc3; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONWARNINGS=ignore
SHIM=out/regional_pilot_20261028/shim:.
TRAIN_PATH=$D/stage301:$D/stage305:$D/stage90:$D:$SHIM
mkdir -p "$O"/{logs,ckpt,exports,curves,repeat} "$A"/{runs,logs,preempted}
R=adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_s$SEED     # R's own run (stage 267)
RUN=adni_n4_96_codebatch_predict0_c512_20k_j1p5_aeenc_scanonly_s$SEED
COMMON=(--pool tail --t1key t1 --real --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 512
    --code-batches "$REBUILD" --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual --seed "$SEED")
gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | head -n 1)
echo "$(date '+%F %T') START stage 333, seed $SEED on $(hostname); gpu $gpu"
[ -e "$O/DONE_s$SEED" ] && { echo "$(date '+%F %T') JOB DONE seed $SEED (done before this start)"; exit 0; }

trained() { grep -qax DONE "$1" 2> /dev/null && [ -e "$2/report.json" ]; }

# Gate P's repeat: R's shifts, 500 steps.
old=$O/repeat/${R/_20k_/_500_} oldlog=$O/logs/${R/_20k_/_500_}.log
if ! trained "$oldlog" "$old"; then
    rm -rf "$old"
    PYTHONPATH=$TRAIN_PATH python "$H/whole333.py" train "$BANK" "$old" cold 500 500 "${COMMON[@]}" --jitter 3 > "$oldlog" 2>&1
    trained "$oldlog" "$old" || stop "seed $SEED: the repeat of R's first steps did not finish: $(tail -n 1 "$oldlog" | cut -c1-160)"
fi
echo "$(date '+%F %T') the repeat of R's first 500 steps is done"

tries=0 status=0
until trained "$A/logs/$RUN.log" "$A/runs/$RUN"; do
    [ $tries -ge 2 ] && stop "seed $SEED: the trainer stopped twice (last status $status)"
    [ $tries -gt 0 ] && sleep "$PAUSE"
    tries=$((tries + 1))
    HEADER="$(date '+%F %T') $RUN on $(hostname) ($gpu): whole333.py train, stage301/warm.py $BANK cold $STEPS $EVERY ${COMMON[*]} --jitter 1.5 --resume-every $SAVE" \
        PYTHONPATH=$TRAIN_PATH PY=python \
        bash "$D/stage301/run_resumable.sh" "$A/logs/$RUN.log" "$A/runs/$RUN" "$A/preempted" -- \
        python "$H/whole333.py" train "$BANK" "$A/runs/$RUN" cold "$STEPS" "$EVERY" "${COMMON[@]}" --jitter 1.5 --resume-every "$SAVE"
    status=$?
done
grep -qa '^whole scans, .* shifts of up to 1.5 voxels' "$A/logs/$RUN.log" || stop "seed $SEED: no line on the scans and shifts in its log"
grep -qa '^input: the scan alone' "$A/logs/$RUN.log" || stop "seed $SEED: no scan-only line in its log"
python "$H/whole333.py" repeat "$A/logs/$R.log" "$A/runs/$R/report.json" "$oldlog" "$A/runs/$RUN/report.json" "$O/repeat_s$SEED.json" \
    || stop "seed $SEED: gate P's numbers cannot be read"
stop_at=$(python "$H/whole333.py" curve "$A/runs/$RUN/report.json" "$A/logs/$RUN.log" "$SEED" "$STEPS" "$EVERY" "$O/curves/s$SEED.json") \
    || stop "seed $SEED: no complete validation curve"
echo "$(date '+%F %T') trained; stopping point $stop_at"

good_export() {  # FILE STEP: the file loads, holds 512 units a scan and records that step
    [ -f "$1" ] && PYTHONPATH='' python -c "import json, sys, numpy as np
d = np.load(sys.argv[1]); m = json.loads(str(d['meta']))
sys.exit(not (m['step'] == int(sys.argv[2]) and d['code_train'].shape[2] == 512 and np.isfinite(d['code_test']).all()))" "$1" "$2" 2> /dev/null
}
for step in $(printf '%s\n' "$stop_at" "$STEPS" | sort -nu); do  # as stage 272 exported R's checkpoints
    name=${RUN}_step$(printf %05d "$step")
    good_export "$O/exports/$name.npz" "$step" && continue
    rm -f "$O/exports/$name.npz"
    mkdir -p "$O/ckpt/$name"
    cp "$A/runs/$RUN/report.json" "$O/ckpt/$name/report.json"
    ln -sfn "$(realpath "$A/runs/$RUN")/model_$(printf %05d "$step").pt" "$O/ckpt/$name/model.pt"
    PYTHONPATH=$D/stage228:$D/stage90:$D:$SHIM python "$D/stage228/export228.py" "$O/exports" "$O/ckpt/$name" >> "$O/logs/export_s$SEED.log" 2>&1
    good_export "$O/exports/$name.npz" "$step" || stop "seed $SEED: no good export at step $step"
done
echo "$stop_at" > "$O/DONE_s$SEED"
echo "$(date '+%F %T') JOB DONE seed $SEED"

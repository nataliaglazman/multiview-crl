#!/bin/bash
# Stage 415 (rules: causal/stage415/NOTES.md) inside one Run:ai V100: one seed. Stage 333's 2 mm run with 256 small matches at the 8 mm layer added, weight 4.
#   bash out/burden_feasibility_20261102/stage415/job_train415.sh SEED
# First gate P (weight 0 gives stage 333's own first 500 steps), then the run (saved every 1,000 steps: a pod that starts again goes on from there), its check (gate T) and its codes at
# step 20,000 and at stage 333's stopping step. Uses at most 80 minutes of a graphics card over all its starts, so three jobs stay within the approved 4 GPU hours.
# Always exits 0 (Run:ai would start the pod again); the last line says how it ended. S415_* shorten a test on made-up scans; no job sets them.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102
A=${S415_ADNI:-$D/adni} BANK=${S415_BANK:-$D/adni/bank_n4_96}
STEPS=${S415_STEPS:-20000} EVERY=${S415_EVERY:-2000} SAVE=${S415_SAVE:-1000} REBUILD=${S415_REBUILD:-500} LIMIT=${S415_LIMIT:-4800}
H=$D/stage415 O=$A/stage415
SEED=${1:?usage: job_train415.sh SEED}
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
case "$SEED" in 42) BEST=14000 ;; 1) BEST=12000 ;; 2) BEST=6000 ;; *) stop "unsupported seed $SEED" ;; esac  # where stage 333's run stops
BEST=${S415_BEST:-$BEST}
export S415_BOXES=$A/stage212/parcels212.npz
for pair in stage415/NOTES.md:71276f123a53 stage415/local415.py:97ef4359c192 stage415/warm.py:f08825ef319e stage415/whole415.py:481097bb451e stage333/whole333.py:6d8974e37ec5 stage305/region305.py:502d51356a57 \
    stage301/run_resumable.sh:66e1cef73170 stage301/resume301.py:da1d4f253b04 stage228/warm.py:9a37181e57fe stage228/export228.py:e39d2e2c8bc3 stage90/adni_width.py:04369a9e05ec; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
[ "$(sha256sum "$S415_BOXES" | cut -c1-12)" = "${S415_BOXES_SHA:-9d7f0db99139}" ] || stop "other boxes than stage 212's"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONWARNINGS=ignore
SHIM=out/regional_pilot_20261028/shim:.
TRAIN_PATH=$H:$D/stage333:$D/stage305:$D/stage90:$D:$SHIM
mkdir -p "$O"/{logs,ckpt,exports,curves,repeat} "$A"/{runs,logs,preempted}
gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | head -n 1)
echo "$(date '+%F %T') START stage 415, seed $SEED on $(hostname); gpu $gpu"
[ -e "$O/DONE_s$SEED" ] && { echo "$(date '+%F %T') JOB DONE seed $SEED (done before this start)"; exit 0; }
used=$(cat "$O/seconds_s$SEED" 2> /dev/null || echo 0); used=${used:-0}
left() { echo $((LIMIT - used - SECONDS)); }
(while sleep 10; do echo $((used + SECONDS)) > "$O/seconds_s$SEED.new" && mv "$O/seconds_s$SEED.new" "$O/seconds_s$SEED"; done) & clock=$!
trap 'kill $clock 2> /dev/null' EXIT
[ "$(left)" -gt 60 ] || stop "seed $SEED: its $LIMIT s of graphics card are used up"

S=adni_n4_96_codebatch_predict0_c512_20k_j1p5_aeenc_scanonly_s$SEED      # stage 333's run
RUN=adni_n4_96_codebatch_predict0_small256w4_c512_20k_j1p5_aeenc_scanonly_s$SEED
FLAGS=(--pool tail --t1key t1 --real --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 512
    --code-batches "$REBUILD" --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual --seed "$SEED" --jitter 1.5)
trained() { grep -qax DONE "$1" 2> /dev/null && [ -e "$2/report.json" ]; }

old=$O/repeat/${RUN/_small256w4_c512_20k_/_small256w0_c512_500_} oldlog=$O/logs/repeat_s$SEED.log
if [ ! -e "$O/repeat_s$SEED.json" ] || ! grep -q '"passes": true' "$O/repeat_s$SEED.json"; then
    rm -rf "$old"
    PYTHONPATH=$TRAIN_PATH timeout "$(left)" python "$H/whole415.py" train 0 "$BANK" "$old" cold 500 500 "${FLAGS[@]}" > "$oldlog" 2>&1
    trained "$oldlog" "$old" || stop "seed $SEED: the repeat did not finish: $(tail -n 1 "$oldlog" | cut -c1-160)"
    said=$(PYTHONPATH=$TRAIN_PATH python "$H/whole415.py" same "$A/logs/$S.log" "$A/runs/$S/report.json" "$oldlog" "$O/repeat_s$SEED.json" 2>&1) || stop "seed $SEED: $said"
    echo "$(date '+%F %T') $said"
fi

tries=0 status=0
until trained "$A/logs/$RUN.log" "$A/runs/$RUN"; do
    [ $tries -ge 2 ] && stop "seed $SEED: the trainer stopped twice (last status $status): $(tail -n 1 "$A/logs/$RUN.log" | cut -c1-160)"
    [ "$(left)" -gt 60 ] || stop "seed $SEED: its $LIMIT s of graphics card are used up"
    tries=$((tries + 1))
    HEADER="$(date '+%F %T') $RUN on $(hostname) ($gpu): whole415.py train 4, stage415/warm.py $BANK cold $STEPS $EVERY ${FLAGS[*]} --resume-every $SAVE" \
        PYTHONPATH=$TRAIN_PATH PY=python \
        timeout "$(left)" bash "$D/stage301/run_resumable.sh" "$A/logs/$RUN.log" "$A/runs/$RUN" "$A/preempted" -- \
        python "$H/whole415.py" train 4 "$BANK" "$A/runs/$RUN" cold "$STEPS" "$EVERY" "${FLAGS[@]}" --resume-every "$SAVE"
    status=$?
done
for line in '^whole scans, .* shifts of up to 1.5 voxels' '^input: the scan alone' '^small matches: .* weight 4.0'; do
    grep -qa "$line" "$A/logs/$RUN.log" || stop "seed $SEED: its log lacks: $line"
done
said=$(PYTHONPATH=$TRAIN_PATH python "$H/whole415.py" check "$A/runs/$RUN/report.json" "$A/logs/$RUN.log" "$A/runs/$S/report.json" "$SEED" "$STEPS" "$EVERY" "$O/curves/s$SEED.json" 2>&1) || stop "seed $SEED: gate T: $said"
echo "$(date '+%F %T') trained; $said"

good_export() {  # FILE STEP
    [ -f "$1" ] && PYTHONPATH='' python -c "import json, sys, numpy as np
d = np.load(sys.argv[1]); m = json.loads(str(d['meta']))
sys.exit(not (m['step'] == int(sys.argv[2]) and d['code_train'].shape[2] == 512 and np.isfinite(d['code_test']).all()))" "$1" "$2" 2> /dev/null
}
for step in "$BEST" "$STEPS"; do
    name=${RUN}_step$(printf %05d "$step")
    good_export "$O/exports/$name.npz" "$step" && continue
    rm -f "$O/exports/$name.npz"; mkdir -p "$O/ckpt/$name"
    cp "$A/runs/$RUN/report.json" "$O/ckpt/$name/report.json"
    ln -sfn "$(realpath "$A/runs/$RUN")/model_$(printf %05d "$step").pt" "$O/ckpt/$name/model.pt"
    PYTHONPATH=$D/stage228:$D/stage90:$D:$SHIM python "$D/stage228/export228.py" "$O/exports" "$O/ckpt/$name" >> "$O/logs/export_s$SEED.log" 2>&1
    good_export "$O/exports/$name.npz" "$step" || stop "seed $SEED: no good export at step $step: $(tail -n 1 "$O/logs/export_s$SEED.log" | cut -c1-160)"
done
n=$(cat "$A/logs/$RUN.log" "$O"/logs/*_s"$SEED".log "$O/curves/s$SEED.json" "$O/repeat_s$SEED.json" | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true)
[ "$n" = 0 ] || stop "seed $SEED: the logs hold a subject ID ($n lines)"
echo $((used + SECONDS)) > "$O/DONE_s$SEED"
echo "$(date '+%F %T') JOB DONE seed $SEED, $((used + SECONDS)) s of graphics card in all"

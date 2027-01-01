#!/bin/bash
# Stage 432 (rules: causal/stage432/NOTES.md) inside one Run:ai V100: stage 344's 2 mm autoencoder whose codes must draw the OTHER scan type.
#   bash out/burden_feasibility_20261102/stage432/job_train432.sh SEED
# Saved every 1,000 steps: a pod that starts again goes on from there. At most S432_LIMIT seconds of a graphics card over all its starts.
# Always exits 0 (Run:ai would start the pod again); the last line says how it ended. S432_* shorten a test on made-up scans; no job sets them.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102
A=${S432_ADNI:-$D/adni} BANK=${S432_BANK:-$D/adni/bank_n4_96}
STEPS=${S432_STEPS:-20000} EVERY=${S432_EVERY:-2000} SAVE=${S432_SAVE:-1000} REBUILD=${S432_REBUILD:-500}
H=$D/stage432 O=$A/stage432
SEED=${1:?SEED}
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
case "$SEED" in 42|1|2) ;; *) stop "unsupported seed $SEED" ;; esac
LIMIT=${S432_LIMIT:-5400}
me=s$SEED
for pair in stage432/NOTES.md:c8d8cd3cc146 stage432/warm.py:c401261905ec stage432/whole432.py:19061c801dc7 stage333/whole333.py:6d8974e37ec5 stage305/region305.py:502d51356a57 stage301/run_resumable.sh:66e1cef73170 stage301/resume301.py:da1d4f253b04 stage90/adni_width.py:04369a9e05ec; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONWARNINGS=ignore
SHIM=out/regional_pilot_20261028/shim:.
TRAIN_PATH=$H:$D/stage333:$D/stage305:$D/stage90:$D:$SHIM
mkdir -p "$O"/{logs,curves} "$A"/{runs,logs,preempted}
gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | head -n 1)
echo "$(date '+%F %T') START stage 432, $me on $(hostname); gpu $gpu"
[ -e "$O/DONE_$me" ] && { echo "$(date '+%F %T') JOB DONE $me (done before this start)"; exit 0; }
used=$(cat "$O/seconds_$me" 2> /dev/null || echo 0); used=${used:-0}
left() { echo $((LIMIT - used - SECONDS)); }
(while sleep 10; do echo $((used + SECONDS)) > "$O/seconds_$me.new" && mv "$O/seconds_$me.new" "$O/seconds_$me"; done) & clock=$!
trap 'kill $clock 2> /dev/null' EXIT
[ "$(left)" -gt 60 ] || stop "$me: its $LIMIT s of graphics card are used up"

RUN=adni_n4_96_codebatch_predict0_drawsother_c512_20k_j1p5_aerecon_scanonly_s$SEED
Q=${RUN/_drawsother_/_}      # stage 344's run of this seed
FLAGS=(--pool tail --t1key t1 --real --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 512
    --code-batches "$REBUILD" --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual --seed "$SEED" --jitter 1.5 --recon-only --recon-other)
trained() { grep -qax DONE "$1" 2> /dev/null && [ -e "$2/report.json" ]; }

tries=0 status=0
until trained "$A/logs/$RUN.log" "$A/runs/$RUN"; do
    [ $tries -ge 2 ] && stop "$me: the trainer stopped twice (last status $status): $(tail -n 1 "$A/logs/$RUN.log" | cut -c1-160)"
    [ "$(left)" -gt 60 ] || stop "$me: its $LIMIT s of graphics card are used up"
    tries=$((tries + 1))
    HEADER="$(date '+%F %T') $RUN on $(hostname) ($gpu): whole432.py train, stage432/warm.py $BANK cold $STEPS $EVERY ${FLAGS[*]} --resume-every $SAVE" \
        PYTHONPATH=$TRAIN_PATH PY=python \
        timeout "$(left)" bash "$D/stage301/run_resumable.sh" "$A/logs/$RUN.log" "$A/runs/$RUN" "$A/preempted" -- \
        python "$H/whole432.py" train "$BANK" "$A/runs/$RUN" cold "$STEPS" "$EVERY" "${FLAGS[@]}" --resume-every "$SAVE"
    status=$?
done
for line in '^whole scans, .* shifts of up to 1.5 voxels' '^input: the scan alone' '^reconstruction only (stage 222 A' '^stage 432: each scan type'; do
    grep -qa "$line" "$A/logs/$RUN.log" || stop "$me: its log lacks: $line"
done
said=$(python "$H/whole432.py" check "$A/runs/$RUN/report.json" "$A/logs/$RUN.log" "$A/runs/$Q/report.json" "$SEED" "$STEPS" "$EVERY" "$O/curves/$me.json" 2>&1) || stop "$me: gate T: $said"
echo "$(date '+%F %T') trained; $said"

for step in $((STEPS / 2)) "$STEPS"; do [ -s "$A/runs/$RUN/model_$(printf %05d "$step").pt" ] || stop "$me: the network of step $step was not kept"; done
n=$(cat "$A/logs/$RUN.log" "$O/curves/$me.json" | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true)
[ "$n" = 0 ] || stop "$me: the logs hold a subject ID ($n lines)"
echo $((used + SECONDS)) > "$O/DONE_$me"
echo "$(date '+%F %T') JOB DONE $me, $((used + SECONDS)) s of graphics card in all"

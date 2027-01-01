#!/bin/bash
# Stage 445 (rules: causal/stage445/RULES.md, RULES_ADD.md) inside one Run:ai V100: stage 364's contrastive run at 4 times the contrast, with one change: a training person's FLAIR shows another person's amount.
#   bash out/burden_feasibility_20261102/stage445/job_train445.sh 1|2|3      (the seed)
# Stage 438's job, adapted: stage 364's trainer and settings, saved every 1,000 steps; a pod that starts again goes on from there. It reads nothing from the network. Always exits 0 (Run:ai would start the pod again);
# the last line says how it ended. At most 1 hour of a graphics card over all its starts. S445_* shorten a trial on made-up scans; no job sets them.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102
A=$D/adni
H=$D/stage445 O=$A/stage445
SEED=${1:-}
fail() { echo "$(date '+%F %T') JOB FAILED$*"; exit 0; }
stop() { fail ": $*"; }
STEPS=${S445_STEPS:-20000} EVERY=${S445_EVERY:-2000} SAVE=${S445_SAVE:-1000} REBUILD=${S445_REBUILD:-500} PAUSE=${S445_PAUSE:-30} LIMIT=${S445_LIMIT:-3600}
[[ $# = 1 && "$SEED" =~ ^[123]$ ]] || stop "no such seed: '$*'"
for pair in stage445/RULES.md:b8fef42f03a7 stage445/RULES_ADD.md:3087b9f42896 stage445/encode445.py:28d8c9f3a197 stage445/check445.py:b3b4d8737832 stage364/banks.sha256:d1ec770d34d4 stage333/whole333.py:6d8974e37ec5 stage305/region305.py:502d51356a57 stage301/warm.py:74919e5963e4 stage301/run_resumable.sh:66e1cef73170 stage301/resume301.py:da1d4f253b04 stage228/warm.py:9a37181e57fe stage228/export228.py:e39d2e2c8bc3 stage90/adni_width.py:04369a9e05ec stage355/pilot355.py:2d7a858535a8 stage355/next355.py:36f532ef7bf4 stage355/spots355.py:c69f6529f12f stage343/spots343.py:88c5921f8e9f stage340/spot340.py:3c23bb5a72d7 stage340/again340.py:f8fbf1dfc454 stage330/window330.py:4ae52d88c660 stage345/score345.py:50ed14697e87 stage305/score305.py:2eef42049537 stage281/core281.py:f670bf5e227f stage260/score260.py:1b4d75bfdf3e stage187/code_to_code.py:161ddf192cb7; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONWARNINGS=ignore
SHIM=out/regional_pilot_20261028/shim:.
PLACE=8ebd35b20030 SHARES=d33683eb00f6
[ -e "$O/STOP" ] && stop "the stage was stopped"
mkdir -p "$O"/{logs,ckpt,exports,curves,runs,preempted} || stop "no folder"
TAG=D_s$SEED BANK=$O/bank_spots32x4diff
OLD=adni_n4_96_spots32x4_codebatch_predict0_c512_20k_j1p5_aeenc_scanonly_s$SEED RUN=adni_n4_96_spots32x4diff_codebatch_predict0_c512_20k_j1p5_aeenc_scanonly_s$SEED
LOG=$O/logs/$RUN.log REF=$A/runs/$OLD/report.json
FLAGS=(--pool tail --t1key t1 --real --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 512
    --code-batches "$REBUILD" --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual --seed "$SEED" --jitter 1.5)
gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | head -n 1)
echo "$(date '+%F %T') START stage 445, D, seed $SEED, limit $LIMIT s, on $(hostname); gpu $gpu"
used=$(cat "$O/seconds_$TAG" 2> /dev/null || echo 0); used=${used:-0}
left() { echo $((LIMIT - used - SECONDS)); }
[ -e "$O/DONE_$TAG" ] && { echo "$(date '+%F %T') JOB DONE $TAG (done before this start)"; exit 0; }
[ -e "$REF" ] || stop "stage 364's run is not there"
(cd "$A/stage355" && grep " bank_spots32x4/" "$OLDPWD/$D/stage364/banks.sha256" | sha256sum --check --quiet --strict) > /dev/null 2>&1 || stop "the scans are not stage 364's"
[ "$(sha256sum "$A/stage355/place.json" | cut -c1-12)" = "$PLACE" ] && [ "$(sha256sum "$A/stage355/draw/draw_flair.npz" | cut -c1-12)" = "$SHARES" ] || stop "the places are not stage 355's"

late() { fail " hour limit: $TAG has used its $LIMIT s of graphics card"; }
memory() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2> /dev/null | head -n 1 | tr -dc 0-9; }
(   # counts the card's seconds, and the memory in use
    most=0 said=""
    while sleep "${S445_LOOK:-5}"; do
        echo $((used + SECONDS)) > "$O/seconds_$TAG.new" && mv "$O/seconds_$TAG.new" "$O/seconds_$TAG"
        now=$(memory); [ "${now:-0}" -gt "$most" ] && { most=$now; echo "$most" > "$O/memory_$TAG"; }
        [ -z "$said" ] && grep -qaE '^step +50 global' "$LOG" 2> /dev/null && { said=1; echo "$(date '+%F %T') $TAG: after the first 50 steps ${now:-?} MiB of the card's memory in use, most so far $most MiB"; }
    done
) & look=$!
trap 'kill $look 2> /dev/null' EXIT

PYTHONPATH_DRAW=$H:$D/stage355:$D/stage345:$D/stage343:$D/stage340:$D/stage330:$D/stage317:$D/stage305:$D/stage281:$D/stage260:$D/stage222:$D/stage251:$D/stage187:$D/stage288:$D/stage90:$D:$SHIM
if [ ! -e "$BANK/bank_meta.json" ]; then
    PYTHONPATH=$PYTHONPATH_DRAW python "$H/encode445.py" bank "$BANK" --adni "$A" > "$O/logs/bank_$TAG.log" 2>&1 || stop "$TAG: the scans: $(tail -n 1 "$O/logs/bank_$TAG.log" | cut -c1-200)"
    grep -E '^(SHUFFLE|DRAWN|BANK DONE)' "$O/logs/bank_$TAG.log"
fi
[ -e "$BANK/bank_meta.json" ] && cmp -s "$BANK/train_t1.npy" "$A/stage355/bank_spots32x4/train_t1.npy" || stop "$TAG: the training people's T1 scans are not stage 364's"
echo "$(date '+%F %T') $TAG: the training people's T1 scans are stage 364's, byte for byte"

trained() { grep -qax DONE "$1" 2> /dev/null && [ -e "$2/report.json" ]; }
tries=0 status=0
until trained "$LOG" "$O/runs/$RUN"; do
    [ $tries -ge 2 ] && stop "$TAG: the trainer stopped twice (last status $status): $(tail -n 1 "$LOG" | cut -c1-160)"
    [ $tries -gt 0 ] && sleep "$PAUSE"
    [ "$(left)" -gt 0 ] || late
    tries=$((tries + 1))
    HEADER="$(date '+%F %T') $RUN on $(hostname) ($gpu): whole333.py train, stage301/warm.py $BANK cold $STEPS $EVERY ${FLAGS[*]} --resume-every $SAVE" \
        PYTHONPATH=$D/stage301:$D/stage333:$D/stage305:$D/stage90:$D:$SHIM PY=python \
        timeout -k 60 "$(left)" bash "$D/stage301/run_resumable.sh" "$LOG" "$O/runs/$RUN" "$O/preempted" -- \
        python "$D/stage333/whole333.py" train "$BANK" "$O/runs/$RUN" cold "$STEPS" "$EVERY" "${FLAGS[@]}" --resume-every "$SAVE"
    status=$?
    [ "$(left)" -gt 0 ] || trained "$LOG" "$O/runs/$RUN" || late
done
for line in '^whole scans, .* shifts of up to 1.5 voxels' '^input: the scan alone'; do
    grep -qa "$line" "$LOG" || stop "$TAG: its log lacks: $line"
done
said=$(PYTHONPATH=$H python "$H/check445.py" "$O/runs/$RUN/report.json" "$LOG" "$REF" "$SEED" "$STEPS" "$EVERY" "$O/curves/$TAG.json" 2>&1) \
    || stop "$TAG: $(tail -n 1 <<< "$said" | cut -c1-400)"
grep -a 's/step' "$LOG" | tail -n 1 | grep -oE '[0-9.]+s/step' | tr -d 's/tep' > "$O/steptime_$TAG"
echo "$(date '+%F %T') trained; $said; $(cat "$O/steptime_$TAG") s a step; most memory of the card in use $(cat "$O/memory_$TAG" 2> /dev/null || echo '?') MiB"

good_export() {  # FILE STEP: the file loads, holds 512 units a scan and records that step
    [ -f "$1" ] && PYTHONPATH='' python -c "import json, sys, numpy as np
d = np.load(sys.argv[1]); m = json.loads(str(d['meta']))
sys.exit(not (m['step'] == int(sys.argv[2]) and d['code_train'].shape[2] == 512 and np.isfinite(d['code_test']).all()))" "$1" "$2" 2> /dev/null
}
name=${TAG}_step$(printf %05d "$STEPS")
if ! good_export "$O/exports/$name.npz" "$STEPS"; then
    rm -f "$O/exports/$name.npz"
    mkdir -p "$O/ckpt/$name" && cp "$O/runs/$RUN/report.json" "$O/ckpt/$name/report.json" || stop "$TAG: no folder for the export"
    ln -sfn "$(realpath "$O/runs/$RUN")/model_$(printf %05d "$STEPS").pt" "$O/ckpt/$name/model.pt"
    PYTHONPATH=$D/stage228:$D/stage90:$D:$SHIM python "$D/stage228/export228.py" "$O/exports" "$O/ckpt/$name" >> "$O/logs/export_$TAG.log" 2>&1
    good_export "$O/exports/$name.npz" "$STEPS" || stop "$TAG: no good export at step $STEPS: $(tail -n 1 "$O/logs/export_$TAG.log" | cut -c1-160)"
fi
n=$(cat "$LOG" "$O/logs/export_$TAG.log" "$O/curves/$TAG.json" | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true)
[ "$n" = 0 ] || stop "$TAG: the logs hold a subject ID ($n lines)"
echo $((used + SECONDS)) > "$O/seconds_$TAG"
echo "$RUN" > "$O/DONE_$TAG"
echo "$(date '+%F %T') JOB DONE $TAG; $((used + SECONDS)) s of graphics card in all"

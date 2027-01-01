#!/bin/bash
# Stage 355, the pilot (rules: causal/stage355/NOTES.md), inside one Run:ai V100: one run on the 2 mm scans with spots, seed 42, 20,000 steps, then the reads of its codes.
#   bash out/burden_feasibility_20261102/stage355/job_train355.sh con_K|ae_K          K: 4, 8, 16, 32, or one of them with x4 behind it (4 times the contrast)
# con: stage 333's command (its S). ae: stage 344's Q with the set-up that stage 353's round 1 chose (adni/stage353/CHOICE). Stage 353's job, adapted: saved every 1,000 steps, a pod that
# starts again goes on from there. Always exits 0 (Run:ai would start the pod again); the last line says how it ended. S355_* shorten a trial on made-up scans; no job sets them.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102; A=$D/adni H=$D/stage355 O=$D/adni/stage355
TAG=${1:-}
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
[[ "$TAG" =~ ^(con|ae)_(4|8|16|32)(x4)?$ ]] || stop "no such run: $TAG"
KIND=${TAG%%_*} STRENGTH=${TAG#*_}
STEPS=${S355_STEPS:-20000} EVERY=${S355_EVERY:-2000} SAVE=${S355_SAVE:-1000} REBUILD=${S355_REBUILD:-500} PAUSE=${S355_PAUSE:-30}
for pair in stage355/pilot355.py:2d7a858535a8 stage355/next355.py:36f532ef7bf4 stage355/spots355.py:c69f6529f12f stage353/whole353.py:29a39a67a551 stage353/warm.py:87efbcb4e239 stage333/whole333.py:6d8974e37ec5 \
    stage305/region305.py:502d51356a57 stage301/warm.py:74919e5963e4 stage301/run_resumable.sh:66e1cef73170 stage301/resume301.py:da1d4f253b04 stage228/warm.py:9a37181e57fe \
    stage228/export228.py:e39d2e2c8bc3 stage90/adni_width.py:04369a9e05ec stage345/score345.py:50ed14697e87 stage343/spots343.py:88c5921f8e9f stage340/spot340.py:3c23bb5a72d7 \
    stage340/again340.py:f8fbf1dfc454 stage330/window330.py:4ae52d88c660 stage305/score305.py:2eef42049537 stage281/core281.py:f670bf5e227f stage260/score260.py:1b4d75bfdf3e \
    stage187/code_to_code.py:161ddf192cb7; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
[ -e "$O/STOP" ] && stop "the stage was stopped"
BANK=$O/bank_spots$STRENGTH
[ -s "$BANK/bank_meta.json" ] || stop "no scans at $BANK"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONWARNINGS=ignore
SHIM=out/regional_pilot_20261028/shim:.
mkdir -p "$O"/{logs,ckpt,exports,curves,parts,lows} "$A"/{runs,logs,preempted}
START=$D/stage333/whole333.py TRAINER=stage301 SETUP=- BATCHES=(--code-batches "$REBUILD" --code-neighbours 31)
PARTNER=adni_n4_96_codebatch_predict0_c512_20k_j1p5_aeenc_scanonly_s42 # stage 333's S
if [ "$KIND" = ae ]; then
    SETUP=$(cat "$A/stage353/CHOICE" 2> /dev/null)
    PARTNER=adni_n4_96_codebatch_predict0_c512_20k_j1p5_aerecon_scanonly_s42 # stage 344's Q
    case "$SETUP" in
        A) ;;
        B) BATCHES=(--uniform) ;;
        C) BATCHES=(--uniform --lr 3e-4) START=$D/stage353/whole353.py TRAINER=stage353 ;;
        *) stop "stage 353 has not chosen the autoencoder's set-up" ;;
    esac
fi
RUN=$(PYTHONPATH=$H python -c "import pilot355, sys; print(pilot355.run_name(*sys.argv[1:]))" "$TAG" "$SETUP") || stop "no name for $TAG"
FLAGS=(--pool tail --t1key t1 --real --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 512
    "${BATCHES[@]}" --keep-checkpoints --backbone ae --cut-residual --seed 42 --jitter 1.5)
[ "$KIND" = ae ] && FLAGS+=(--recon-only)
gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | head -n 1)
echo "$(date '+%F %T') START stage 355, $TAG, set-up $SETUP on $(hostname); gpu $gpu"
[ -e "$O/DONE_$TAG" ] && { echo "$(date '+%F %T') JOB DONE $TAG (done before this start)"; exit 0; }

trained() { grep -qax DONE "$A/logs/$RUN.log" 2> /dev/null && [ -e "$A/runs/$RUN/report.json" ]; }
tries=0 status=0
until trained; do
    [ $tries -ge 2 ] && stop "$TAG: the trainer stopped twice (last status $status): $(tail -n 1 "$A/logs/$RUN.log" | cut -c1-160)"
    [ $tries -gt 0 ] && sleep "$PAUSE"
    tries=$((tries + 1))
    HEADER="$(date '+%F %T') $RUN on $(hostname) ($gpu): $(basename "$START") train, $TRAINER/warm.py $BANK cold $STEPS $EVERY ${FLAGS[*]} --resume-every $SAVE" \
        PYTHONPATH=$D/$TRAINER:$D/stage333:$D/stage305:$D/stage90:$D:$SHIM PY=python \
        bash "$D/stage301/run_resumable.sh" "$A/logs/$RUN.log" "$A/runs/$RUN" "$A/preempted" -- \
        python "$START" train "$BANK" "$A/runs/$RUN" cold "$STEPS" "$EVERY" "${FLAGS[@]}" --resume-every "$SAVE"
    status=$?
done
for line in '^whole scans, .* shifts of up to 1.5 voxels' '^input: the scan alone'; do
    grep -qa "$line" "$A/logs/$RUN.log" || stop "$TAG: its log lacks: $line"
done
said=$(python "$H/pilot355.py" run "$A/runs/$RUN/report.json" "$A/logs/$RUN.log" "$A/runs/$PARTNER/report.json" "$TAG" "$SETUP" "$STEPS" "$EVERY" "$O/curves/$TAG.json" 2>&1) || stop "$TAG: $said"
echo "$(date '+%F %T') trained; $said"

good_export() {  # FILE STEP: the file loads, holds 512 units a scan and records that step
    [ -f "$1" ] && PYTHONPATH='' python -c "import json, sys, numpy as np
d = np.load(sys.argv[1]); m = json.loads(str(d['meta']))
sys.exit(not (m['step'] == int(sys.argv[2]) and d['code_train'].shape[2] == 512 and np.isfinite(d['code_test']).all()))" "$1" "$2" 2> /dev/null
}
for step in $(seq 0 "$EVERY" "$STEPS"); do
    name=${TAG}_step$(printf %05d "$step")
    good_export "$O/exports/$name.npz" "$step" && continue
    rm -f "$O/exports/$name.npz"
    mkdir -p "$O/ckpt/$name" && cp "$A/runs/$RUN/report.json" "$O/ckpt/$name/report.json"
    if [ "$step" = 0 ]; then
        PYTHONPATH=$D/$TRAINER:$D/stage90:$D:$SHIM python "$H/pilot355.py" start "$O/ckpt/$name" "$O/ckpt/$name/model.pt" >> "$O/logs/export_$TAG.log" 2>&1 || stop "$TAG: no network at step 0"
    else
        ln -sfn "$(realpath "$A/runs/$RUN")/model_$(printf %05d "$step").pt" "$O/ckpt/$name/model.pt"
    fi
    PYTHONPATH=$D/stage228:$D/stage90:$D:$SHIM python "$D/stage228/export228.py" "$O/exports" "$O/ckpt/$name" >> "$O/logs/export_$TAG.log" 2>&1
    good_export "$O/exports/$name.npz" "$step" || stop "$TAG: no good export at step $step: $(tail -n 1 "$O/logs/export_$TAG.log" | cut -c1-160)"
done
echo "$(date '+%F %T') the codes are written"
READ_PATH=$H:$D/stage345:$D/stage343:$D/stage340:$D/stage330:$D/stage317:$D/stage305:$D/stage281:$D/stage260:$D/stage222:$D/stage251:$D/stage187:$D/stage288:$D/stage90:$D:$SHIM
PYTHONPATH=$READ_PATH python "$H/pilot355.py" read "$O/parts/$TAG.tmp.npz" "$TAG" --adni "$A" --steps "$STEPS" --every "$EVERY" > "$O/logs/read_$TAG.log" 2>&1 \
    || stop "$TAG: read: $(tail -n 1 "$O/logs/read_$TAG.log" | cut -c1-200)"
mv "$O/parts/$TAG.tmp.npz" "$O/parts/$TAG.npz"
echo "$RUN" > "$O/DONE_$TAG"
echo "$(date '+%F %T') JOB DONE $TAG; $(tail -n 1 "$O/logs/read_$TAG.log")"

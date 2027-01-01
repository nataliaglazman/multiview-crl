#!/bin/bash
# Stage 364 (rules: causal/stage364/NOTES.md), inside one Run:ai V100: one of stage 355's four runs with another training seed, 20,000 steps, then its codes. Stage 355's job_train355.sh, adapted.
#   bash out/burden_feasibility_20261102/stage364/job_train364.sh con_32_s1 (con|ae, 32|32x4, s1|s2|s3)
# It reads nothing: the reads wait until all twelve runs are done. A pod that starts again goes on from the last save. Always exits 0; the last line says how it ended. S364_* shorten a trial on made-up scans; no job sets them.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102; A=$D/adni H=$D/stage364 O=$D/adni/stage364 B=$D/adni/stage355
TAG=${1:-}
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
[[ "$TAG" =~ ^(con|ae)_32(x4)?_s[123]$ ]] || stop "no such run: $TAG"
KIND=${TAG%%_*} SEED=${TAG##*_s}; STRENGTH=${TAG#*_}; STRENGTH=${STRENGTH%_s*}
STEPS=${S364_STEPS:-20000} EVERY=${S364_EVERY:-2000} SAVE=${S364_SAVE:-1000} REBUILD=${S364_REBUILD:-500} PAUSE=${S364_PAUSE:-30}
for pair in stage364/score364.py:0cd6098dc7f3 stage364/banks.sha256:d1ec770d34d4 stage355/pilot355.py:2d7a858535a8 stage355/next355.py:36f532ef7bf4 stage355/spots355.py:c69f6529f12f stage353/whole353.py:29a39a67a551 stage353/warm.py:87efbcb4e239 stage333/whole333.py:6d8974e37ec5 \
    stage305/region305.py:502d51356a57 stage301/warm.py:74919e5963e4 stage301/run_resumable.sh:66e1cef73170 stage301/resume301.py:da1d4f253b04 stage228/warm.py:9a37181e57fe \
    stage228/export228.py:e39d2e2c8bc3 stage90/adni_width.py:04369a9e05ec stage345/score345.py:50ed14697e87 stage343/spots343.py:88c5921f8e9f stage340/spot340.py:3c23bb5a72d7 \
    stage340/again340.py:f8fbf1dfc454 stage330/window330.py:4ae52d88c660 stage305/score305.py:2eef42049537 stage281/core281.py:f670bf5e227f stage260/score260.py:1b4d75bfdf3e \
    stage187/code_to_code.py:161ddf192cb7; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
[ -e "$O/STOP" ] && stop "the stage was stopped"
BANK=$B/bank_spots$STRENGTH
[ -s "$BANK/bank_meta.json" ] || stop "no scans at $BANK"
(cd "$B" && grep " bank_spots$STRENGTH/" "../../stage364/banks.sha256" | sha256sum --check --quiet --strict) > /dev/null 2>&1 || stop "the scans are not stage 355's"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONWARNINGS=ignore
SHIM=out/regional_pilot_20261028/shim:.
mkdir -p "$O"/{logs,ckpt,exports,curves} "$A"/{runs,logs,preempted}
START=$D/stage333/whole333.py TRAINER=stage301 BATCHES=(--code-batches "$REBUILD" --code-neighbours 31)
if [ "$KIND" = ae ]; then # stage 353's choice, set-up C, as in stage 355
    [ "$(cat "$A/stage353/CHOICE" 2> /dev/null)" = C ] || stop "stage 353's choice is not C"
    BATCHES=(--uniform --lr 3e-4) START=$D/stage353/whole353.py TRAINER=stage353
fi
name() { PYTHONPATH=$H:$D/stage355 python "$H/score364.py" name "$1"; }
RUN=$(name "$TAG") && PILOT=$(name "${KIND}_${STRENGTH}_s42") || stop "no name for $TAG"
[ -e "$A/runs/$PILOT/report.json" ] || stop "no pilot run $PILOT"
FLAGS=(--pool tail --t1key t1 --real --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 512
    "${BATCHES[@]}" --keep-checkpoints --backbone ae --cut-residual --seed "$SEED" --jitter 1.5)
[ "$KIND" = ae ] && FLAGS+=(--recon-only)
gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | head -n 1)
echo "$(date '+%F %T') START stage 364, $TAG on $(hostname); gpu $gpu"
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
said=$(PYTHONPATH=$H:$D/stage355 python "$H/score364.py" run "$A/runs/$RUN/report.json" "$A/logs/$RUN.log" "$A/runs/$PILOT/report.json" "$TAG" "$STEPS" "$EVERY" "$O/curves/$TAG.json" 2>&1) || stop "$TAG: $said"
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
        PYTHONPATH=$D/$TRAINER:$D/stage90:$D:$SHIM python "$D/stage355/pilot355.py" start "$O/ckpt/$name" "$O/ckpt/$name/model.pt" >> "$O/logs/export_$TAG.log" 2>&1 || stop "$TAG: no network at step 0"
    else
        ln -sfn "$(realpath "$A/runs/$RUN")/model_$(printf %05d "$step").pt" "$O/ckpt/$name/model.pt"
    fi
    PYTHONPATH=$D/stage228:$D/stage90:$D:$SHIM python "$D/stage228/export228.py" "$O/exports" "$O/ckpt/$name" >> "$O/logs/export_$TAG.log" 2>&1
    good_export "$O/exports/$name.npz" "$step" || stop "$TAG: no good export at step $step: $(tail -n 1 "$O/logs/export_$TAG.log" | cut -c1-160)"
done
echo "$(date '+%F %T') the codes are written"
echo "$RUN" > "$O/DONE_$TAG"
echo "$(date '+%F %T') JOB DONE $TAG"

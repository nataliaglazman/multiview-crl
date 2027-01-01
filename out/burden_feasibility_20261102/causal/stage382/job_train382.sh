#!/bin/bash
# Stage 382 (rules: causal/stage382/NOTES.md), inside one Run:ai V100: one contrastive run with swapped cubes on stage 355's scans, 20,000 steps, then its codes, then the matching of swapped cubes in new people.
# Written by make_jobs382.py from job_train382.template (stage 364's job_train364.sh, adapted).   bash out/burden_feasibility_20261102/stage382/job_train382.sh swap_32_s1 (s1|s2|s3)
# It reads nothing. A pod that starts again goes on from the last save. Always exits 0; the last line says how it ended. S382_* shorten a trial on made-up scans; no job sets them.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102; A=$D/adni H=$D/stage382 O=$D/adni/stage382 BANK=$D/adni/stage355/bank_spots32
TAG=${1:-}
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
[[ "$TAG" =~ ^swap_32_s[123]$ ]] || stop "no such run: $TAG"
SEED=${TAG##*_s}
STEPS=${S382_STEPS:-20000} EVERY=${S382_EVERY:-2000} SAVE=${S382_SAVE:-1000} REBUILD=${S382_REBUILD:-500} PAUSE=${S382_PAUSE:-30} MATCH=${S382_MATCH:-400}
for pair in stage364/score364.py:0cd6098dc7f3 stage364/banks.sha256:d1ec770d34d4 stage355/pilot355.py:2d7a858535a8 stage355/next355.py:36f532ef7bf4 stage355/spots355.py:c69f6529f12f \
    stage333/whole333.py:6d8974e37ec5 stage305/region305.py:502d51356a57 stage301/run_resumable.sh:66e1cef73170 stage301/resume301.py:da1d4f253b04 stage228/warm.py:9a37181e57fe \
    stage228/export228.py:e39d2e2c8bc3 stage90/adni_width.py:04369a9e05ec stage345/score345.py:50ed14697e87 stage343/spots343.py:88c5921f8e9f stage340/spot340.py:3c23bb5a72d7 \
    stage340/again340.py:f8fbf1dfc454 stage330/window330.py:4ae52d88c660 stage305/score305.py:2eef42049537 stage281/core281.py:f670bf5e227f stage260/score260.py:1b4d75bfdf3e \
    stage187/code_to_code.py:161ddf192cb7 stage382/warm.py:7bbb6fd0169d stage382/whole382.py:db60a49a7d1d stage382/cubes382.py:f1af552464e5 stage382/match382.py:962625971a69 \
    stage382/score382.py:c08bb4293ef0; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
[ -e "$O/STOP" ] && stop "the stage was stopped"
(cd "$A/stage355" && grep " bank_spots32/" "../../stage364/banks.sha256" | sha256sum --check --quiet --strict) > /dev/null 2>&1 || stop "GATE 1: the scans are not stage 355's"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONWARNINGS=ignore
SHIM=out/regional_pilot_20261028/shim:.
mkdir -p "$O"/{logs,ckpt,exports,curves,match} "$A"/{runs,logs,preempted}
name() { PYTHONPATH=$H:$D/stage364:$D/stage355 python "$H/score382.py" name "$1"; }
PARTNER=con_32_s$SEED
RUN=$(name "$TAG") && PLAIN=$(name "$PARTNER") || stop "no name for $TAG"
CODES=$A/stage364/exports/${PARTNER}_step$(printf %05d "$STEPS").npz
[ -e "$A/runs/$PLAIN/report.json" ] && [ -e "$CODES" ] || stop "no partner run $PLAIN"
FLAGS=(--pool tail --t1key t1 --real --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 512
    --code-batches "$REBUILD" --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual --seed "$SEED" --jitter 1.5 --cube-swap)
gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | head -n 1)
echo "$(date '+%F %T') START stage 382, $TAG on $(hostname); gpu $gpu; gate 1 passes: the scans are stage 355's"
[ -e "$O/DONE_$TAG" ] && { echo "$(date '+%F %T') JOB DONE $TAG (done before this start)"; exit 0; }

trained() { grep -qax DONE "$A/logs/$RUN.log" 2> /dev/null && [ -e "$A/runs/$RUN/report.json" ]; }
tries=0 status=0
until trained; do
    [ $tries -ge 2 ] && stop "$TAG: the trainer stopped twice (last status $status): $(tail -n 1 "$A/logs/$RUN.log" | cut -c1-160)"
    [ $tries -gt 0 ] && sleep "$PAUSE"
    tries=$((tries + 1))
    HEADER="$(date '+%F %T') $RUN on $(hostname) ($gpu): whole382.py train, stage382/warm.py $BANK cold $STEPS $EVERY ${FLAGS[*]} --resume-every $SAVE" \
        PYTHONPATH=$H:$D/stage333:$D/stage305:$D/stage90:$D:$SHIM PY=python \
        bash "$D/stage301/run_resumable.sh" "$A/logs/$RUN.log" "$A/runs/$RUN" "$A/preempted" -- \
        python "$H/whole382.py" train "$BANK" "$A/runs/$RUN" cold "$STEPS" "$EVERY" "${FLAGS[@]}" --resume-every "$SAVE"
    status=$?
done
for line in '^whole scans, .* shifts of up to 1.5 voxels' '^input: the scan alone' '^cube swap: rows 17 to 32'; do
    grep -qa "$line" "$A/logs/$RUN.log" || stop "$TAG: its log lacks: $line"
done
said=$(PYTHONPATH=$H:$D/stage364:$D/stage355 python "$H/score382.py" run "$A/runs/$RUN/report.json" "$A/logs/$RUN.log" "$A/runs/$PLAIN/report.json" "$TAG" "$STEPS" "$EVERY" "$O/curves/$TAG.json" 2>&1) || stop "$TAG: $said"
echo "$(date '+%F %T') trained; $said"

good_export() {  # FILE STEP: the file loads, holds 512 units a scan and records that step
    [ -f "$1" ] && PYTHONPATH='' python -c "import json, sys, numpy as np
d = np.load(sys.argv[1]); m = json.loads(str(d['meta']))
sys.exit(not (m['step'] == int(sys.argv[2]) and d['code_train'].shape[2] == 512 and np.isfinite(d['code_test']).all()))" "$1" "$2" 2> /dev/null
}
for step in $(seq 0 "$EVERY" "$STEPS"); do
    name=${TAG}_step$(printf %05d "$step")
    good_export "$O/exports/$name.npz" "$step" && continue
    [ -e "$O/exports/$name.npz" ] && mv "$O/exports/$name.npz" "$O/exports/$name.bad$RANDOM"
    mkdir -p "$O/ckpt/$name" && cp "$A/runs/$RUN/report.json" "$O/ckpt/$name/report.json"
    if [ "$step" = 0 ]; then
        PYTHONPATH=$H:$D/stage90:$D:$SHIM python "$D/stage355/pilot355.py" start "$O/ckpt/$name" "$O/ckpt/$name/model.pt" >> "$O/logs/export_$TAG.log" 2>&1 || stop "$TAG: no network at step 0"
    else
        ln -sfn "$(realpath "$A/runs/$RUN")/model_$(printf %05d "$step").pt" "$O/ckpt/$name/model.pt"
    fi
    PYTHONPATH=$D/stage228:$D/stage90:$D:$SHIM python "$D/stage228/export228.py" "$O/exports" "$O/ckpt/$name" >> "$O/logs/export_$TAG.log" 2>&1
    good_export "$O/exports/$name.npz" "$step" || stop "$TAG: no good export at step $step: $(tail -n 1 "$O/logs/export_$TAG.log" | cut -c1-160)"
done
echo "{\"sha256\": \"$(sha256sum "$O/exports/$name.npz" | cut -c1-64)\"}" > "$O/curves/$TAG.sha.json"
echo "$(date '+%F %T') the codes are written"
PYTHONPATH=$H:$D/stage305:$D/stage90:$D:$SHIM python "$H/match382.py" "$O/match/$TAG.json" "$BANK" "$A/runs/$RUN" "$A/runs/$PLAIN" "$CODES" --batches "$MATCH" > "$O/logs/match_$TAG.log" 2>&1 \
    || stop "$TAG: the matching: $(tail -n 1 "$O/logs/match_$TAG.log" | cut -c1-160)"
echo "$RUN" > "$O/DONE_$TAG"
echo "$(date '+%F %T') JOB DONE $TAG"

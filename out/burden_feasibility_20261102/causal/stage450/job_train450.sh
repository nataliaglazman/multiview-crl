#!/bin/bash
# Stage 450 (rules: causal/stage450/RULES.md) inside one Run:ai V100: one 2 mm whole-brain contrastive run, stage 404's set-up D with a throwaway matching network behind the 512 numbers.
#   bash out/burden_feasibility_20261102/stage450/job_train450.sh 42|1|2
# After stage 438's job: saved every 1,000 steps, a pod that starts again goes on from there; at most 1.6 hours of a graphics card over all its starts. Always exits 0 (Run:ai would start the pod again); the last
# line says how it ended. S450_* shorten or redirect a trial on made-up scans; no job sets them.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102
A=${S450_ADNI:-$D/adni}
H=$D/stage450 O=$A/stage450
SEED=${1:-}
fail() { echo "$(date '+%F %T') JOB FAILED$*"; exit 0; }
stop() { fail ": $*"; }
STEPS=${S450_STEPS:-20000} EVERY=${S450_EVERY:-2000} SAVE=${S450_SAVE:-1000} REBUILD=${S450_REBUILD:-500} PAUSE=${S450_PAUSE:-30} LIMIT=${S450_LIMIT:-5760}
case "$SEED" in 42 | 1 | 2) ;; *) stop "no such run: seed '$SEED'" ;; esac
[ $# = 1 ] || stop "one word is needed"
for pair in stage450/RULES.md:33d07abf94f8 stage450/check450.py:3fc2409bb837 stage450/whole450.py:b40acfdf0364 stage450/warm.py:a23b0356f05f stage450/saved450.txt:ddd1e74f31fe stage333/whole333.py:6d8974e37ec5 stage305/region305.py:502d51356a57 stage301/run_resumable.sh:66e1cef73170 stage301/resume301.py:da1d4f253b04 stage228/warm.py:9a37181e57fe stage228/export228.py:e39d2e2c8bc3 stage90/adni_width.py:04369a9e05ec; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONWARNINGS=ignore
SHIM=out/regional_pilot_20261028/shim:.
[ -e "$O/STOP" ] && stop "the stage was stopped"
mkdir -p "$O"/{logs,ckpt,exports,curves,runs,preempted} || stop "no folder"
TAG=H_s$SEED BANK=$A/bank_n4_96
RUN=adni_n4_96_s450_head128_codebatch_b64_predict0_c512_20k_j1p5_aeenc_scanonly_s$SEED
LOG=$O/logs/$RUN.log REF=stage404/runs/adni_n4_96_s404_codebatch_b64_predict0_c512_20k_j1p5_aeenc_scanonly_s$SEED/report.json
FLAGS=(--pool tail --t1key t1 --real --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 512
    --code-batches "$REBUILD" --code-neighbours 63 --batch-size 64 --projector 512 --match-head 128 --keep-checkpoints --backbone ae --cut-residual --seed "$SEED" --jitter 1.5)
gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | head -n 1)
echo "$(date '+%F %T') START stage 450, seed $SEED, limit $LIMIT s, on $(hostname); gpu $gpu"
[ -e "$O/DONE_$TAG" ] && { echo "$(date '+%F %T') JOB DONE $TAG (done before this start)"; exit 0; }
for f in "$REF" bank_n4_96/{train,val,test}_ids.npy; do
    sum=$(awk -v f="$f" '$1 == f {print $2}' "$H/saved450.txt")
    [ -n "$sum" ] && [ "$(sha256sum "$A/$f" 2> /dev/null | cut -c1-12)" = "$sum" ] || stop "$f is not the saved one"
done
used=$(cat "$O/seconds_$TAG" 2> /dev/null || echo 0); used=${used:-0}
left() { echo $((LIMIT - used - SECONDS)); }
late() { fail " hour limit: $TAG has used its $LIMIT s of graphics card"; }
(while sleep "${S450_LOOK:-5}"; do echo $((used + SECONDS)) > "$O/seconds_$TAG.new" && mv "$O/seconds_$TAG.new" "$O/seconds_$TAG"; done) & look=$!
trap 'kill $look 2> /dev/null' EXIT
trained() { grep -qax DONE "$1" 2> /dev/null && [ -e "$2/report.json" ]; }
tries=0 status=0
until trained "$LOG" "$O/runs/$RUN"; do
    [ $tries -ge 2 ] && stop "$TAG: the trainer stopped twice (last status $status): $(tail -n 1 "$LOG" | cut -c1-160)"
    [ $tries -gt 0 ] && sleep "$PAUSE"
    [ "$(left)" -gt 0 ] || late
    tries=$((tries + 1))
    HEADER="$(date '+%F %T') $RUN on $(hostname) ($gpu): whole450.py train, stage450/warm.py $BANK cold $STEPS $EVERY ${FLAGS[*]} --resume-every $SAVE" \
        PYTHONPATH=$H:$D/stage333:$D/stage305:$D/stage90:$D:$SHIM PY=python \
        timeout -k 60 "$(left)" bash "$D/stage301/run_resumable.sh" "$LOG" "$O/runs/$RUN" "$O/preempted" -- \
        python "$H/whole450.py" train "$BANK" "$O/runs/$RUN" cold "$STEPS" "$EVERY" "${FLAGS[@]}" --resume-every "$SAVE"
    status=$?
    [ "$(left)" -gt 0 ] || trained "$LOG" "$O/runs/$RUN" || late
done
for line in '^whole scans, .* shifts of up to 1.5 voxels' '^input: the scan alone'; do
    grep -qa "$line" "$LOG" || stop "$TAG: its log lacks: $line"
done
said=$(PYTHONPATH=$H python "$H/check450.py" run "$O/runs/$RUN/report.json" "$LOG" "$A/$REF" "$SEED" "$STEPS" "$EVERY" "$O/curves/$TAG.json" 2>&1) || stop "$TAG: $(tail -n 1 <<< "$said" | cut -c1-400)"
echo "$(date '+%F %T') trained; $said; $(grep -a 's/step' "$LOG" | tail -n 1 | grep -oE '[0-9.]+s/step')"
good_export() {  # FILE STEP: the file loads, holds 512 units a scan and records that step
    [ -f "$1" ] && PYTHONPATH='' python -c "import json, sys, numpy as np
d = np.load(sys.argv[1]); m = json.loads(str(d['meta']))
sys.exit(not (m['step'] == int(sys.argv[2]) and d['code_train'].shape[2] == 512 and np.isfinite(d['code_test']).all()))" "$1" "$2" 2> /dev/null
}
name=${RUN}_step$(printf %05d "$STEPS")
if ! good_export "$O/exports/$name.npz" "$STEPS"; then
    rm -f "$O/exports/$name.npz"
    mkdir -p "$O/ckpt/$name" && cp "$O/runs/$RUN/report.json" "$O/ckpt/$name/report.json" || stop "$TAG: no folder for the export"
    ln -sfn "$(realpath "$O/runs/$RUN")/model_$(printf %05d "$STEPS").pt" "$O/ckpt/$name/model.pt"
    PYTHONPATH=$D/stage228:$D/stage90:$D:$SHIM python "$D/stage228/export228.py" "$O/exports" "$O/ckpt/$name" >> "$O/logs/export_$TAG.log" 2>&1
    good_export "$O/exports/$name.npz" "$STEPS" || stop "$TAG: no good export at step $STEPS: $(tail -n 1 "$O/logs/export_$TAG.log" | cut -c1-160)"
fi
said=$(PYTHONPATH=$H python "$H/check450.py" people "$O/exports/$name.npz" "$BANK" 2>&1) || stop "$TAG: $(tail -n 1 <<< "$said" | cut -c1-300)"
echo "$(date '+%F %T') $said"
n=$(cat "$LOG" "$O/logs/export_$TAG.log" "$O/curves/$TAG.json" | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true)
[ "$n" = 0 ] || stop "$TAG: the logs hold a subject ID ($n lines)"
ln -sfn "$name.npz" "$O/exports/$TAG.npz"
echo $((used + SECONDS)) > "$O/seconds_$TAG"
echo "$RUN" > "$O/DONE_$TAG"
echo "$(date '+%F %T') JOB DONE $TAG; $((used + SECONDS)) s of graphics card in all"

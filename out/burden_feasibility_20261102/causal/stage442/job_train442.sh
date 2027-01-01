#!/bin/bash
# Stage 442 (rules: causal/stage442/RULES.md) inside one Run:ai V100: a saved 2 mm network trained a third longer.
#   bash out/burden_feasibility_20261102/stage442/job_train442.sh CF|AF|AP|CS 42|1|2
# CF: stage 404's contrastive network + made-up movement and look; AF: stage 353's autoencoder + the same, drawing the undisturbed scan, + the two-versions penalty; AP: AF without that penalty; CS: stage 404's + one scanner group a batch.
# Stage 438's job, adapted: saved every 500 steps, a pod that starts again goes on from there. Always exits 0 (Run:ai would start the pod again); the last line says how it ended.
# At most 1.5 hours (CF), 1 hour 50 (AF, AP), 40 minutes (CS) of a graphics card over all its starts. S442_* shorten or redirect a trial on made-up scans; no job sets them.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102
A=${S442_ADNI:-$D/adni}
H=$D/stage442 O=$A/stage442
ARM=${1:-} SEED=${2:-}
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
[ $# = 2 ] || stop "two words are needed"
case "$SEED" in 42 | 1 | 2) ;; *) stop "no seed '$SEED'" ;; esac
SAVE=${S442_SAVE:-500} REBUILD=${S442_REBUILD:-500} PAUSE=${S442_PAUSE:-30} TABLE=$O/scanner_groups.npz
CON=(--code-batches "$REBUILD" --code-neighbours 63 --batch-size 64)
FROM=$A/stage404/runs/adni_n4_96_s404_codebatch_b64_predict0_c512_20k_j1p5_aeenc_scanonly_s$SEED FILE=model_20000.pt
STEPS=${S442_STEPS:-6700} EVERY=${S442_EVERY:-1675} NAME=codebatch_b64_predict0_c512_7k_j1p5_aeenc
case "$ARM" in
    CF) LIMIT=${S442_LIMIT:-5400} SET=("${CON[@]}" --move --look strong) ;;
    CS) LIMIT=${S442_LIMIT:-2400} SET=("${CON[@]}" --scanner-batches "$TABLE") ;;
    AF | AP) LIMIT=${S442_LIMIT:-6600} SET=(--uniform --lr 3e-4 --recon-only --move --look strong) STEPS=${S442_LONG:-13300} EVERY=${S442_EVERY:-3325} NAME=uniform_lr3e4_predict0_c512_13k_j1p5_aerecon
        FROM=$A/runs/adni_n4_96_uniform_lr3e4_predict0_c512_40k_j1p5_aerecon_scanonly_s$SEED FILE=model_40000.pt ;;
    *) stop "no arm '$ARM'" ;;
esac
FILE=${S442_FILE:-$FILE}
[ "$ARM" = AF ] && SET+=(--same-code auto)
for pair in stage442/RULES.md:c6d3b727666e stage442/check442run.py:e6abcf7f5bc8 stage442/whole442.py:1f73753863d6 stage442/warm.py:6988f8870e1b stage442/move442.py:4befc1394c05 stage442/disturb442.py:dac43484a508 stage442/saved442.txt:6617dd8e5fee \
    stage333/whole333.py:6d8974e37ec5 stage305/region305.py:502d51356a57 stage301/run_resumable.sh:66e1cef73170 stage301/resume301.py:da1d4f253b04 stage228/warm.py:9a37181e57fe stage228/export228.py:e39d2e2c8bc3 stage90/adni_width.py:04369a9e05ec; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONWARNINGS=ignore
SHIM=out/regional_pilot_20261028/shim:.
[ -e "$O/STOP" ] && stop "the stage was stopped"
mkdir -p "$O"/{logs,ckpt,exports,curves,runs,preempted} || stop "no folder"
TAG=${ARM}_s$SEED BANK=$A/bank_n4_96
RUN=adni_n4_96_s442${ARM,,}_${NAME}_scanonly_s$SEED
LOG=$O/logs/$RUN.log
FLAGS=(--pool tail --t1key t1 --real --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 512
    "${SET[@]}" --keep-checkpoints --backbone ae --cut-residual --seed "$SEED" --jitter 1.5 --continue-from "$FROM/$FILE")
gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | head -n 1)
echo "$(date '+%F %T') START stage 442, $ARM, seed $SEED, limit $LIMIT s, on $(hostname); gpu $gpu"
[ -e "$O/DONE_$TAG" ] && { echo "$(date '+%F %T') JOB DONE $TAG (done before this start)"; exit 0; }
for f in "$FROM/$FILE" "$FROM/report.json" "$BANK/train_ids.npy" "$BANK/val_ids.npy" "$TABLE"; do
    sum=$(awk -v f="${f#"$A"/}" '$1 == f {print $2}' "$H/saved442.txt")
    [ -n "$sum" ] && [ "$(sha256sum "$f" 2> /dev/null | cut -c1-12)" = "$sum" ] || stop "${f#"$A"/} is not the saved one"
done
python "$H/check442run.py" table "$TABLE" "$BANK" > /dev/null 2>&1 || stop "the scanner table is not of these people"
used=$(cat "$O/seconds_$TAG" 2> /dev/null || echo 0); used=${used:-0}
left() { echo $((LIMIT - used - SECONDS)); }
late() { echo "$(date '+%F %T') JOB FAILED hour limit: $TAG has used its $LIMIT s of graphics card"; exit 0; }
( while sleep "${S442_LOOK:-5}"; do echo $((used + SECONDS)) > "$O/seconds_$TAG.new" && mv "$O/seconds_$TAG.new" "$O/seconds_$TAG"; done ) & look=$!
trap 'kill $look 2> /dev/null' EXIT

trained() { grep -qax DONE "$1" 2> /dev/null && [ -e "$2/report.json" ]; }
tries=0 status=0
until trained "$LOG" "$O/runs/$RUN"; do
    [ $tries -ge 2 ] && stop "$TAG: the trainer stopped twice (last status $status): $(tail -n 1 "$LOG" | cut -c1-160)"
    [ $tries -gt 0 ] && sleep "$PAUSE"
    [ "$(left)" -gt 0 ] || late
    tries=$((tries + 1))
    HEADER="$(date '+%F %T') $RUN on $(hostname) ($gpu): whole442.py train $BANK cold $STEPS $EVERY ${FLAGS[*]} --resume-every $SAVE" \
        PYTHONPATH=$H:$D/stage333:$D/stage305:$D/stage90:$D:$SHIM PY=python \
        timeout -k 60 "$(left)" bash "$D/stage301/run_resumable.sh" "$LOG" "$O/runs/$RUN" "$O/preempted" -- \
        python "$H/whole442.py" train "$BANK" "$O/runs/$RUN" cold "$STEPS" "$EVERY" "${FLAGS[@]}" --resume-every "$SAVE"
    status=$?
    [ "$(left)" -gt 0 ] || trained "$LOG" "$O/runs/$RUN" || late
done
said=$(python "$H/check442run.py" run "$O/runs/$RUN/report.json" "$LOG" "$FROM/report.json" "$ARM" "$SEED" "$STEPS" "$EVERY" "$O/curves/$TAG.json" 2>&1) || stop "$TAG: $(tail -n 1 <<< "$said" | cut -c1-400)"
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
said=$(python "$H/check442run.py" people "$O/exports/$name.npz" "$BANK" 2>&1) || stop "$TAG: $(tail -n 1 <<< "$said" | cut -c1-300)"
n=$(cat "$LOG" "$O/logs/export_$TAG.log" "$O/curves/$TAG.json" | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true)
[ "$n" = 0 ] || stop "$TAG: the logs hold a subject ID ($n lines)"
ln -sfn "$name.npz" "$O/exports/$TAG.npz"
echo $((used + SECONDS)) > "$O/seconds_$TAG"
echo "$RUN" > "$O/DONE_$TAG"
echo "$(date '+%F %T') JOB DONE $TAG; $said; $((used + SECONDS)) s of graphics card in all"

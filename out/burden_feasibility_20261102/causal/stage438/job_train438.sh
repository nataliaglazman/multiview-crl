#!/bin/bash
# Stage 438 (rules: causal/stage438/RULES.md) inside one Run:ai V100: one 2 mm whole-brain run on one of stage 418's two new splits of the people.
#   bash out/burden_feasibility_20261102/stage438/job_train438.sh T|AE a|b 42|1
# T: stage 404's final run of set-up D (contrastive, batch 64, 63 look-alike neighbours, 20,000 steps); AE: stage 353's final run of set-up C (autoencoder, random batches, learning rate 3e-4, batch 32, 40,000 steps).
# At the end the box averages of the inner layer with 8 mm cells are saved too (RULES_ADD.md); if that fails the run still counts. Only the scan folder and the output folder differ from those runs. Stage 424's job, adapted: stage 404's trainer unchanged, saved every 1,000 steps, a pod that starts again goes on from there. Always exits 0
# (Run:ai would start the pod again); the last line says how it ended. At most 1.5 hours (T) or 3 hours (AE) of a graphics card over all its starts. S438_* shorten or redirect a trial on made-up scans; no job sets them.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102
A=${S438_ADNI:-$D/adni}
H=$D/stage438 O=$A/stage438
MODEL=${1:-} SPLIT=${2:-} SEED=${3:-}
fail() { echo "$(date '+%F %T') JOB FAILED$*"; exit 0; }
stop() { fail ": $*"; }
EVERY=${S438_EVERY:-2000} SAVE=${S438_SAVE:-1000} REBUILD=${S438_REBUILD:-500} PAUSE=${S438_PAUSE:-30}
case "$MODEL" in
    T) STEPS=${S438_STEPS:-20000} LENGTH=20k LIMIT=${S438_LIMIT:-5400} KIND=codebatch_b64 LOSS=aeenc SET=(--code-batches "$REBUILD" --code-neighbours 63 --batch-size 64)
        REF=stage404/runs/adni_n4_96_s404_codebatch_b64_predict0_c512_20k_j1p5_aeenc_scanonly_s$SEED/report.json ;;
    AE) STEPS=${S438_LONG:-40000} LENGTH=40k LIMIT=${S438_LIMIT:-10800} KIND=uniform_lr3e4 LOSS=aerecon SET=(--uniform --lr 3e-4 --recon-only)
        REF=runs/adni_n4_96_uniform_lr3e4_predict0_c512_40k_j1p5_aerecon_scanonly_s$SEED/report.json ;;
    *) stop "no model '$MODEL'" ;;
esac
case "$SPLIT $SEED" in "a 42" | "a 1" | "b 42" | "b 1") ;; *) stop "no such run: split '$SPLIT', seed '$SEED'" ;; esac
[ $# = 3 ] || stop "three words are needed"
for pair in stage438/RULES.md:9a114ed406cc stage438/check438.py:78538d412f3b stage438/saved438.txt:761bb65755a3 stage438/RULES_ADD.md:bd70eeede1fd stage438/inner438.py:a1b6e20a911c stage438/inner438.txt:8522d85b0d9d stage404/whole404.py:e4ab24261a38 stage404/warm.py:0b6b681387e7 \
    stage333/whole333.py:6d8974e37ec5 stage305/region305.py:502d51356a57 stage301/run_resumable.sh:66e1cef73170 stage301/resume301.py:da1d4f253b04 stage228/warm.py:9a37181e57fe \
    stage228/export228.py:e39d2e2c8bc3 stage90/adni_width.py:04369a9e05ec; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONWARNINGS=ignore
SHIM=out/regional_pilot_20261028/shim:.
[ -e "$O/STOP" ] && stop "the stage was stopped"
mkdir -p "$O"/{logs,ckpt,exports,curves,runs,preempted} || stop "no folder"
TAG=${MODEL}_${SPLIT}_s$SEED BANK=$A/stage418n2/$SPLIT/bank_n4_96
RUN=adni_n4_96_s438${SPLIT}_${KIND}_predict0_c512_${LENGTH}_j1p5_${LOSS}_scanonly_s$SEED
LOG=$O/logs/$RUN.log
FLAGS=(--pool tail --t1key t1 --real --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 512
    "${SET[@]}" --keep-checkpoints --backbone ae --cut-residual --seed "$SEED" --jitter 1.5)
gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | head -n 1)
echo "$(date '+%F %T') START stage 438, $MODEL, split $SPLIT, seed $SEED, limit $LIMIT s, on $(hostname); gpu $gpu"
used=$(cat "$O/seconds_$TAG" 2> /dev/null || echo 0); used=${used:-0}
left() { echo $((LIMIT - used - SECONDS)); }
inner() { # the addition (RULES_ADD.md): the 8 mm layer's box averages, once the run is done and marked as done. Whatever happens here, the run stays done.
    local f sum said="" t; t=$(($(left) - 60)); [ "$t" -gt "${S438_INNER:-900}" ] && t=${S438_INNER:-900}
    if [ ! -e "$O/INNER_$TAG" ] && [ ! -e "$O/NOINNER_$TAG" ]; then
        mkdir -p "$O/inner/$TAG"
        while read -r f sum; do f=${f/#adni/$A}; [ -e "$f" ] || f=$D/$f; [ "$(sha256sum "$f" 2> /dev/null | cut -c1-12)" = "$sum" ] || said="$f is not the checked $sum"; done < "$H/inner438.txt"
        [ -n "$said" ] || [ "$t" -ge 1 ] || said="no time left within the hour limit"
        if [ -z "$said" ]; then
            PYTHONPATH=$H:$D/stage437:$D/stage432:$D/stage90:$D:$SHIM timeout -k 20 "$t" python "$H/inner438.py" export "$O" "$A" "$MODEL" "$SPLIT" "$SEED" "$STEPS" "$RUN" > "$O/logs/inner_$TAG.log" 2>&1 \
                || said="status $?: $(tail -n 1 "$O/logs/inner_$TAG.log" | cut -c1-200)"
            grep -q "^INNER LAYER (2, " "$O/logs/inner_$TAG.log" || said=${said:-no last line}
            grep -a -q -E '[0-9]{3}_S_[0-9]{3,5}' "$O/logs/inner_$TAG.log" && said="its log holds a subject ID"
        fi
        if [ -z "$said" ]; then echo done > "$O/INNER_$TAG"; else echo "$said" > "$O/NOINNER_$TAG"; fi
        echo $((used + SECONDS)) > "$O/seconds_$TAG"
    fi
    if [ -e "$O/INNER_$TAG" ]; then echo "inner layer saved"; else echo "INNER LAYER MISSING ($(cat "$O/NOINNER_$TAG"))"; fi
}
[ -e "$O/DONE_$TAG" ] && { said=$(inner); echo "$(date '+%F %T') JOB DONE $TAG (done before this start); $said"; exit 0; }
for f in "$REF" stage418n2/$SPLIT/bank_n4_96/{train,val,test}_ids.npy stage418n2/$SPLIT/local/people.npz stage418n2/$SPLIT/ids.npy; do
    sum=$(awk -v f="$f" '$1 == f {print $2}' "$H/saved438.txt")
    [ -n "$sum" ] && [ "$(sha256sum "$A/$f" 2> /dev/null | cut -c1-12)" = "$sum" ] || stop "$f is not the saved one"
done

late() { fail " hour limit: $TAG has used its $LIMIT s of graphics card"; }
memory() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2> /dev/null | head -n 1 | tr -dc 0-9; }
(   # counts the card's seconds, and the memory in use
    most=0 said=""
    while sleep "${S438_LOOK:-5}"; do
        echo $((used + SECONDS)) > "$O/seconds_$TAG.new" && mv "$O/seconds_$TAG.new" "$O/seconds_$TAG"
        now=$(memory); [ "${now:-0}" -gt "$most" ] && { most=$now; echo "$most" > "$O/memory_$TAG"; }
        [ -z "$said" ] && grep -qaE '^step +50 global' "$LOG" 2> /dev/null && { said=1; echo "$(date '+%F %T') $TAG: after the first 50 steps ${now:-?} MiB of the card's memory in use, most so far $most MiB"; }
    done
) & look=$!
trap 'kill $look 2> /dev/null' EXIT

trained() { grep -qax DONE "$1" 2> /dev/null && [ -e "$2/report.json" ]; }
tries=0 status=0
until trained "$LOG" "$O/runs/$RUN"; do
    [ $tries -ge 2 ] && stop "$TAG: the trainer stopped twice (last status $status): $(tail -n 1 "$LOG" | cut -c1-160)"
    [ $tries -gt 0 ] && sleep "$PAUSE"
    [ "$(left)" -gt 0 ] || late
    tries=$((tries + 1))
    HEADER="$(date '+%F %T') $RUN on $(hostname) ($gpu): whole404.py train, stage404/warm.py $BANK cold $STEPS $EVERY ${FLAGS[*]} --resume-every $SAVE" \
        PYTHONPATH=$D/stage404:$D/stage333:$D/stage305:$D/stage90:$D:$SHIM PY=python \
        timeout -k 60 "$(left)" bash "$D/stage301/run_resumable.sh" "$LOG" "$O/runs/$RUN" "$O/preempted" -- \
        python "$D/stage404/whole404.py" train "$BANK" "$O/runs/$RUN" cold "$STEPS" "$EVERY" "${FLAGS[@]}" --resume-every "$SAVE"
    status=$?
    [ "$(left)" -gt 0 ] || trained "$LOG" "$O/runs/$RUN" || late
done
for line in '^whole scans, .* shifts of up to 1.5 voxels' '^input: the scan alone'; do
    grep -qa "$line" "$LOG" || stop "$TAG: its log lacks: $line"
done
said=$(PYTHONPATH=$H python "$H/check438.py" run "$O/runs/$RUN/report.json" "$LOG" "$A/$REF" "$MODEL" "$SPLIT" "$SEED" "$STEPS" "$EVERY" "$O/curves/$TAG.json" 2>&1) \
    || stop "$TAG: $(tail -n 1 <<< "$said" | cut -c1-400)"
grep -a 's/step' "$LOG" | tail -n 1 | grep -oE '[0-9.]+s/step' | tr -d 's/tep' > "$O/steptime_$TAG"
echo "$(date '+%F %T') trained; $said; $(cat "$O/steptime_$TAG") s a step; most memory of the card in use $(cat "$O/memory_$TAG" 2> /dev/null || echo '?') MiB"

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
said=$(PYTHONPATH=$H python "$H/check438.py" people "$O/exports/$name.npz" "$BANK" "$A/stage418n2/$SPLIT" 2>&1) || stop "$TAG: $(tail -n 1 <<< "$said" | cut -c1-300)"
echo "$(date '+%F %T') $said"
n=$(cat "$LOG" "$O/logs/export_$TAG.log" "$O/curves/$TAG.json" | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true)
[ "$n" = 0 ] || stop "$TAG: the logs hold a subject ID ($n lines)"
ln -sfn "$name.npz" "$O/exports/$TAG.npz"
echo $((used + SECONDS)) > "$O/seconds_$TAG"
echo "$RUN" > "$O/DONE_$TAG"
said=$(inner)
echo "$(date '+%F %T') JOB DONE $TAG; $((used + SECONDS)) s of graphics card in all; $said"

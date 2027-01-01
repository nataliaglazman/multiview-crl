#!/bin/bash
# Stage 464 (rules: causal/stage464/NOTES.md) inside one Run:ai V100 of 32 GB: one seed. Stage 421's 1 mm contrastive run with one change: the small matches are answered by the scan's own unmoved picture.
#   bash out/burden_feasibility_20261102/stage464/job_train464.sh SEED
# Gate P (weight 0, the small matches computed all the same, gives stage 276's own first 500 steps); gate M (its memory, and its seconds a step: the run must fit the time left); the run (saved every
# 1,000 steps: a pod that starts again goes on from there); gate T; its codes at step 20,000; described only, if time is left: the small matches' part of the gradient. At most 48,000 s of a graphics
# card over all its starts. Always exits 0 (Run:ai would start the pod again); the last line says how it ended. The S464_* shorten a test on made-up scans; no job sets them.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102
A=${S464_ADNI:-$D/adni} BANK=${S464_BANK:-$D/adni/bank_n4_192}
STEPS=${S464_STEPS:-20000} EVERY=${S464_EVERY:-2000} REBUILD=${S464_REBUILD:-500} LIMIT=${S464_LIMIT:-48000}
H=$D/stage464 O=$A/stage464
SEED=${1:?usage: job_train464.sh SEED}
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
case "$SEED" in 42|1|2) ;; *) stop "unsupported seed $SEED" ;; esac
export S421_BOXES=$D/stage421/boxes421.npz
for pair in stage464/NOTES.md:03748f0d4b4c stage464/local464.py:9b3ed83b8277 stage464/warm.py:42366abc6007 stage464/whole464.py:77775e829fee stage427/local427.py:8041e0b53235 stage415/local415.py:97ef4359c192 stage276/warm.py:7722db0a2a5e stage276/export276.py:1e1537ea7743 stage90/adni_width.py:04369a9e05ec; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
[ "$(sha256sum "$S421_BOXES" | cut -c1-12)" = "${S464_BOXES_SHA:-c991a818952a}" ] || stop "other boxes than stage 212's at 1 mm"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 THREADS=8 PYTHONWARNINGS=ignore
SHIM=out/regional_pilot_20261028/shim:.
TRAIN_PATH=$H:$D/stage427:$D/stage415:$D/stage90:$D:$SHIM
mkdir -p "$O"/{logs,ckpt,exports,curves,repeat} "$A"/{runs,logs,preempted}
gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | head -n 1)
echo "$(date '+%F %T') START stage 464, seed $SEED on $(hostname); gpu $gpu"
mem=$(sed -nE 's/.*, ([0-9]+) MiB.*/\1/p' <<< "$gpu"); [ -z "$mem" ] || [ "$mem" -ge 30000 ] || stop "seed $SEED: a card of $mem MiB is too small"
[ -e "$O/DONE_s$SEED" ] && { echo "$(date '+%F %T') JOB DONE seed $SEED (done before this start)"; exit 0; }
used=$(cat "$O/seconds_s$SEED" 2> /dev/null || echo 0); used=${used:-0}
left() { echo $((LIMIT - used - SECONDS)); }
(while sleep 10; do echo $((used + SECONDS)) > "$O/seconds_s$SEED.new" && mv "$O/seconds_s$SEED.new" "$O/seconds_s$SEED"; done) & clock=$!
trap 'kill $clock 2> /dev/null' EXIT
[ "$(left)" -gt 60 ] || stop "seed $SEED: its $LIMIT s of graphics card are used up"
S=adni_n4_192_codebatch_predict0_c512_20k_j3_aeenc5_scanonly_s$SEED      # stage 276's run; gates P and T read its log and report
RUN=adni_n4_192_codebatch_predict0_unmoved256w4_c512_20k_j3_aeenc5_scanonly_s$SEED
LOG=$A/logs/$RUN.log
FLAGS=(--pool tail --t1key t1 --real --jitter 3 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 512
    --code-batches "$REBUILD" --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual --resume --fifth-conv --seed "$SEED")
trained() { grep -qax DONE "$1" 2> /dev/null && [ -e "$2/report.json" ]; }

old=$O/repeat/${RUN/_unmoved256w4_c512_20k_/_unmoved256w0_c512_500_} oldlog=$O/logs/repeat_s$SEED.log
if ! grep -q '"passes": true' "$O/repeat_s$SEED.json" 2> /dev/null; then
    rm -rf "$old"
    PYTHONPATH=$TRAIN_PATH timeout "$(left)" python "$H/whole464.py" train 0 "$BANK" "$old" cold 500 500 "${FLAGS[@]}" > "$oldlog" 2>&1
    trained "$oldlog" "$old" || stop "seed $SEED: the repeat did not finish: $(tail -n 1 "$oldlog" | cut -c1-160)"
    said=$(PYTHONPATH=$TRAIN_PATH python "$H/whole464.py" same "$A/logs/$S.log" "$A/runs/$S/report.json" "$oldlog" "$O/repeat_s$SEED.json" 2>&1) || stop "seed $SEED: $said"
    echo "$(date '+%F %T') $said"
    pace=$(grep -a 's/step' "$oldlog" | tail -n 1 | grep -oE '[0-9.]+s/step' | tr -d 's/tep')
    echo "$(date '+%F %T') gate M: $pace s a step; $(grep -a '^most memory' "$oldlog")"
    python -c "import sys; sys.exit(float('$pace') * $STEPS + 900 > $(left))" || stop "seed $SEED: gate M: at $pace s a step the run does not fit the $(left) s left; nothing trained"
    rm -rf "$old"
fi

tries=0
until trained "$LOG" "$A/runs/$RUN"; do
    [ $tries -ge 2 ] && stop "seed $SEED: the trainer stopped twice: $(tail -n 1 "$LOG" | cut -c1-160)"
    [ "$(left)" -gt 60 ] || stop "seed $SEED: its $LIMIT s of graphics card are used up"
    tries=$((tries + 1))
    if [ -e "$A/runs/$RUN" ] && [ ! -e "$A/runs/$RUN/resume.pt" ]; then  # stopped before its first save
        P=$A/preempted/${RUN}_$(date +%m%d_%H%M%S); mkdir -p "$P"; mv "$A/runs/$RUN" "$P/"; [ -e "$LOG" ] && mv "$LOG" "$P/"
        echo "$(date '+%F %T') nothing saved yet: moved to $P; training from step 0"
    fi
    if [ -e "$A/runs/$RUN/resume.pt" ]; then echo "$(date '+%F %T') going on after the last save" | tee -a "$LOG"
    else echo "$(date '+%F %T') $RUN on $(hostname) ($gpu): whole464.py train 4, stage464/warm.py $BANK cold $STEPS $EVERY ${FLAGS[*]}" > "$LOG"; fi
    PYTHONPATH=$TRAIN_PATH timeout "$(left)" python "$H/whole464.py" train 4 "$BANK" "$A/runs/$RUN" cold "$STEPS" "$EVERY" "${FLAGS[@]}" >> "$LOG" 2>&1
done
for line in '^fifth convolution: the map is' '^input: the scan alone' '^small matches: 256 boxes, 64 channels at 8 mm, .*own scan, unmoved, weight 4.0'; do
    grep -qaE "$line" "$LOG" || stop "seed $SEED: its log lacks: $line"
done
said=$(PYTHONPATH=$TRAIN_PATH python "$H/whole464.py" check "$A/runs/$RUN/report.json" "$LOG" "$A/runs/$S/report.json" "$SEED" "$STEPS" "$EVERY" "$O/curves/s$SEED.json" 2>&1) || stop "seed $SEED: gate T: $said"
echo "$(date '+%F %T') trained; $said"

good_export() {  # FILE STEP
    [ -f "$1" ] && PYTHONPATH='' python -c "import json, sys, numpy as np
d = np.load(sys.argv[1]); m = json.loads(str(d['meta']))
sys.exit(not (m['step'] == int(sys.argv[2]) and d['code_train'].shape[2] == 512 and np.isfinite(d['code_test']).all()))" "$1" "$2" 2> /dev/null
}
name=${RUN}_step$STEPS
if ! good_export "$O/exports/$name.npz" "$STEPS"; then
    rm -f "$O/exports/$name.npz"; mkdir -p "$O/ckpt/$name"
    cp "$A/runs/$RUN/report.json" "$O/ckpt/$name/report.json"
    ln -sfn "$(realpath "$A/runs/$RUN")/model_$(printf %05d "$STEPS").pt" "$O/ckpt/$name/model.pt"
    PYTHONPATH=$D/stage276:$D/stage90:$D:$SHIM python "$D/stage276/export276.py" "$O/exports" "$O/ckpt/$name" >> "$O/logs/export_s$SEED.log" 2>&1
    good_export "$O/exports/$name.npz" "$STEPS" || stop "seed $SEED: no good export: $(tail -n 1 "$O/logs/export_s$SEED.log" | cut -c1-160)"
fi
rm -f "$A/runs/$RUN/resume.pt"
if [ ! -s "$O/share_s$SEED.json" ] && [ "$(left)" -gt 1800 ]; then  # described only: whatever happens here fails nothing
    PYTHONPATH=$TRAIN_PATH timeout 1500 python "$H/whole464.py" share "$A/runs/$RUN" "$O/share_s$SEED.json" > "$O/logs/share_s$SEED.log" 2>&1 && echo "$(date '+%F %T') $(tail -n 1 "$O/logs/share_s$SEED.log")" || echo "$(date '+%F %T') the share was not measured"
fi
n=$(cat "$LOG" "$O"/logs/*_s"$SEED".log "$O/curves/s$SEED.json" "$O/repeat_s$SEED.json" | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true)
[ "$n" = 0 ] || stop "seed $SEED: the logs hold a subject ID ($n lines)"
echo $((used + SECONDS)) > "$O/DONE_s$SEED"
echo "$(date '+%F %T') JOB DONE seed $SEED, $((used + SECONDS)) s of graphics card in all"

#!/bin/bash
# Stage 421 (rules: causal/stage421/NOTES.md) inside one Run:ai V100 of 32 GB: one seed. Stage 276's 1 mm contrastive run with stage 415's 256 small matches, weight 4.
#   bash out/burden_feasibility_20261102/stage421/job_train421.sh SEED
# Gate P (weight 0, the small matches computed all the same, gives stage 276's own first 500 steps); gate M (its memory, and its seconds a step: the run must fit the time left); the run (saved every
# 1,000 steps: a pod that starts again goes on from there); gate T; its codes at step 20,000. At most 28,000 s of a graphics card over all its starts: three jobs stay under 24 GPU hours.
# Always exits 0 (Run:ai would start the pod again); the last line says how it ended. The other S421_* shorten a test on made-up scans; no job sets them.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102
TAG=${S421_TAG:-}  # another set of scans: a word (a-z, 0-9) that goes into the names of runs, logs and folders, so nothing of the standard set is touched; empty for stage 421's own jobs
A=${S421_ADNI:-$D/adni} BANK=${S421_BANK:-$D/adni/bank_n4_192$TAG}
STEPS=${S421_STEPS:-20000} EVERY=${S421_EVERY:-2000} REBUILD=${S421_REBUILD:-500} LIMIT=${S421_LIMIT:-28000}
H=$D/stage421 O=$A/stage421$TAG
SEED=${1:?usage: job_train421.sh SEED}
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
[[ "$TAG" =~ ^[a-z0-9]*$ ]] && { [ -n "$TAG" ] || [[ "$BANK" == */bank_n4_192 ]] || [ -n "${S421_ADNI:-}" ]; } || stop "another set of scans needs its own S421_TAG (a-z, 0-9)"
case "$SEED" in 42|1|2) ;; *) stop "unsupported seed $SEED" ;; esac
export S421_BOXES=${S421_BOXFILE:-$H/boxes421.npz}
for pair in stage421/NOTES.md:fd8f95569daa stage421/local421.py:9c544a9d9baa stage421/warm.py:24518f19c93e stage421/whole421.py:f14a84369798 stage415/local415.py:97ef4359c192 stage276/warm.py:7722db0a2a5e stage276/export276.py:1e1537ea7743 stage90/adni_width.py:04369a9e05ec; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
[ "$(sha256sum "$S421_BOXES" | cut -c1-12)" = "${S421_BOXES_SHA:-c991a818952a}" ] || stop "other boxes than stage 212's at 1 mm"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 THREADS=8 PYTHONWARNINGS=ignore
SHIM=out/regional_pilot_20261028/shim:.
TRAIN_PATH=$H:$D/stage415:$D/stage90:$D:$SHIM
mkdir -p "$O"/{logs,ckpt,exports,curves,repeat} "$A"/{runs,logs,preempted}
gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | head -n 1)
echo "$(date '+%F %T') START stage 421, seed $SEED on $(hostname); gpu $gpu"
mem=$(sed -nE 's/.*, ([0-9]+) MiB.*/\1/p' <<< "$gpu"); [ -z "$mem" ] || [ "$mem" -ge 30000 ] || stop "seed $SEED: a card of $mem MiB is too small"
[ -e "$O/DONE_s$SEED" ] && { echo "$(date '+%F %T') JOB DONE seed $SEED (done before this start)"; exit 0; }
used=$(cat "$O/seconds_s$SEED" 2> /dev/null || echo 0); used=${used:-0}
left() { echo $((LIMIT - used - SECONDS)); }
(while sleep 10; do echo $((used + SECONDS)) > "$O/seconds_s$SEED.new" && mv "$O/seconds_s$SEED.new" "$O/seconds_s$SEED"; done) & clock=$!
trap 'kill $clock 2> /dev/null' EXIT
[ "$(left)" -gt 60 ] || stop "seed $SEED: its $LIMIT s of graphics card are used up"
S=adni_n4_192${TAG}_codebatch_predict0_c512_20k_j3_aeenc5_scanonly_s$SEED      # stage 276's run (with a tag: the same run on the other scans, needed first; gates P and T read its log and report)
RUN=adni_n4_192${TAG}_codebatch_predict0_small256w4_c512_20k_j3_aeenc5_scanonly_s$SEED
LOG=$A/logs/$RUN.log
FLAGS=(--pool tail --t1key t1 --real --jitter 3 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 512
    --code-batches "$REBUILD" --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual --resume --fifth-conv --seed "$SEED")
trained() { grep -qax DONE "$1" 2> /dev/null && [ -e "$2/report.json" ]; }

old=$O/repeat/${RUN/_small256w4_c512_20k_/_small256w0_c512_500_} oldlog=$O/logs/repeat_s$SEED.log
if ! grep -q '"passes": true' "$O/repeat_s$SEED.json" 2> /dev/null; then
    rm -rf "$old"
    PYTHONPATH=$TRAIN_PATH timeout "$(left)" python "$H/whole421.py" train 0 "$BANK" "$old" cold 500 500 "${FLAGS[@]}" > "$oldlog" 2>&1
    trained "$oldlog" "$old" || stop "seed $SEED: the repeat did not finish: $(tail -n 1 "$oldlog" | cut -c1-160)"
    said=$(PYTHONPATH=$TRAIN_PATH python "$H/whole421.py" same "$A/logs/$S.log" "$A/runs/$S/report.json" "$oldlog" "$O/repeat_s$SEED.json" 2>&1) || stop "seed $SEED: $said"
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
    else echo "$(date '+%F %T') $RUN on $(hostname) ($gpu): whole421.py train 4, stage421/warm.py $BANK cold $STEPS $EVERY ${FLAGS[*]}" > "$LOG"; fi
    PYTHONPATH=$TRAIN_PATH timeout "$(left)" python "$H/whole421.py" train 4 "$BANK" "$A/runs/$RUN" cold "$STEPS" "$EVERY" "${FLAGS[@]}" >> "$LOG" 2>&1
done
for line in '^fifth convolution: the map is' '^input: the scan alone' '^small matches: 256 boxes, 64 channels at 8 mm, .* weight 4.0'; do
    grep -qaE "$line" "$LOG" || stop "seed $SEED: its log lacks: $line"
done
said=$(PYTHONPATH=$TRAIN_PATH python "$H/whole421.py" check "$A/runs/$RUN/report.json" "$LOG" "$A/runs/$S/report.json" "$SEED" "$STEPS" "$EVERY" "$O/curves/s$SEED.json" 2>&1) || stop "seed $SEED: gate T: $said"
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
n=$(cat "$LOG" "$O"/logs/*_s"$SEED".log "$O/curves/s$SEED.json" "$O/repeat_s$SEED.json" | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true)
[ "$n" = 0 ] || stop "seed $SEED: the logs hold a subject ID ($n lines)"
echo $((used + SECONDS)) > "$O/DONE_s$SEED"
echo "$(date '+%F %T') JOB DONE seed $SEED, $((used + SECONDS)) s of graphics card in all"

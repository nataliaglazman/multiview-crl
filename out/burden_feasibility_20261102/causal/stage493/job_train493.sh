#!/bin/bash
# Stage 493, part 2 (rules: RULES2.md) inside one Run:ai V100 of 32 GB: one copy of stage 481's network on 1 mm scans. Stage 421's 1 mm trainer and job script, with part 1's numbers (set D) as the task.
#   bash out/burden_feasibility_20261102/stage493/job_train493.sh SEED        42; 1 and 2 only after Natalia's own yes
# The run (saved every 1,000 steps: a pod that starts again goes on from there; gate M stops it early if it can't finish in time); its check against stage 276's run; its code at step 20,000.
# At most 32,400 s (9 h) of a graphics card over all its starts. Always exits 0 (Run:ai would start the pod again); the last line says how it ended. S493_* shorten a test on made-up scans; no job sets them.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102
A=$D/adni BANK=$D/adni/bank_n4_192
STEPS=${S493_STEPS:-20000} EVERY=${S493_EVERY:-2000} REBUILD=${S493_REBUILD:-500} LIMIT=${S493_LIMIT:-32400}
H=$D/stage493 O=$A/stage493/net
SEED=${1:?usage: job_train493.sh SEED}
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
case "$SEED" in 42) ;; 1|2) [ -e "$H/approved_s$SEED" ] || stop "seed $SEED has no yes" ;; *) stop "unsupported seed $SEED" ;; esac
IN=$A/stage493/asked_D.npz
export S421_BOXES=$D/stage421/boxes421.npz
(cd "$H" && sha256sum -c --quiet frozen2.sha256 && sha256sum -c --quiet frozen.sha256) || stop "a frozen file changed"
for s in 476 481; do (cd "$D/stage$s" && sha256sum -c --quiet frozen.sha256) || stop "stage $s's programs changed"; done
for pair in stage421/local421.py:9c544a9d9baa stage421/warm.py:24518f19c93e stage276/export276.py:1e1537ea7743 stage90/adni_width.py:04369a9e05ec stage421/boxes421.npz:${S493_BOXES_SHA:-c991a818952a} adni/stage493/asked_D.npz:${S493_ASKED_SHA:-bbe3cf7bc4df}; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 THREADS=8 PYTHONWARNINGS=ignore
SHIM=out/regional_pilot_20261028/shim:.
TRAIN_PATH=$H:$D/stage421:$D/stage481:$D/stage476:$D/stage90:$D:$SHIM
mkdir -p "$O"/{logs,ckpt,exports,curves} "$A"/{runs,logs,preempted}
gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | head -n 1)
echo "$(date '+%F %T') START stage 493 part 2, seed $SEED on $(hostname); gpu $gpu"
[ -e "$O/DONE_s$SEED" ] && { echo "$(date '+%F %T') JOB DONE seed $SEED (done before this start)"; exit 0; }
mem=$(sed -nE 's/.*, ([0-9]+) MiB.*/\1/p' <<< "$gpu"); [ "${mem:-0}" -ge "${S493_CARD:-30000}" ] || stop "seed $SEED: a card of ${mem:-no} MiB is too small"
used=$(cat "$O/seconds_s$SEED" 2> /dev/null || echo 0); used=${used:-0}
left() { echo $((LIMIT - used - SECONDS)); }
(while sleep 10; do echo $((used + SECONDS)) > "$O/seconds_s$SEED.new" && mv "$O/seconds_s$SEED.new" "$O/seconds_s$SEED"; done) & clock=$!
trap 'kill $clock 2> /dev/null' EXIT
S=adni_n4_192_codebatch_predict0_c512_20k_j3_aeenc5_scanonly_s$SEED      # stage 276's run
RUN=${S/_c512_/_aimalign493_c512_}
LOG=$A/logs/$RUN.log
FLAGS=(--pool tail --t1key t1 --real --jitter 3 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 512
    --code-batches "$REBUILD" --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual --resume --fifth-conv --seed "$SEED")
[ -s "$A/runs/$S/report.json" ] || stop "stage 276's report is missing"
trained() { grep -qax DONE "$1" 2> /dev/null && [ -e "$2/report.json" ]; }

tries=0
until trained "$LOG" "$A/runs/$RUN"; do
    [ -e "$A/runs/$RUN.stopped" ] && stop "seed $SEED: the run was stopped: $(cat "$A/runs/$RUN.stopped")"
    [ $tries -ge 2 ] && stop "seed $SEED: the trainer stopped twice: $(tail -n 1 "$LOG" | cut -c1-160)"
    [ "$(left)" -gt 60 ] || stop "seed $SEED: its $LIMIT s of graphics card are used up"
    tries=$((tries + 1))
    if [ -e "$A/runs/$RUN" ] && [ ! -e "$A/runs/$RUN/resume.pt" ]; then  # stopped before its first save
        P=$A/preempted/${RUN}_$(date +%m%d_%H%M%S); mkdir -p "$P"; mv "$A/runs/$RUN" "$P/"; [ -e "$LOG" ] && mv "$LOG" "$P/"
        echo "$(date '+%F %T') nothing saved yet: moved to $P; training from step 0"
    fi
    if [ -e "$A/runs/$RUN/resume.pt" ]; then echo "$(date '+%F %T') going on after the last save" | tee -a "$LOG"
    else echo "$(date '+%F %T') $RUN on $(hostname) ($gpu): run493.py train asked_D, stage421/warm.py $BANK cold $STEPS $EVERY ${FLAGS[*]}" > "$LOG"; fi
    S493_LEFT=$(left) PYTHONPATH=$TRAIN_PATH timeout "$(left)" python "$H/run493.py" train "$IN" "$BANK" "$A/runs/$RUN" cold "$STEPS" "$EVERY" "${FLAGS[@]}" >> "$LOG" 2>&1
done
for line in '^aim of stage 418: ' '^stage 481: one answer layer for both codes' '^stage 493: set D' '^stage 493: the faster way gives the same numbers' '^input: the scan alone' '^fifth convolution: the map is' '^small matches: 256 boxes, 64 channels at 8 mm, .* weight 1.0'; do
    grep -qa "$line" "$LOG" || stop "seed $SEED: its log lacks: $line"
done
said=$(PYTHONPATH=$TRAIN_PATH python "$H/run493.py" check "$A/runs/$RUN/report.json" "$LOG" "$A/runs/$S/report.json" "$SEED" "$STEPS" "$EVERY" "$O/curves/s$SEED.json" 2>&1) || stop "seed $SEED: gate 1: $said"
echo "$(date '+%F %T') trained; $said"; grep -a '^gate M\|^most memory' "$LOG" | tail -n 2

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
    PYTHONPATH=$D/stage276:$D/stage90:$D:$SHIM timeout "$(left)" python "$D/stage276/export276.py" "$O/exports" "$O/ckpt/$name" >> "$O/logs/export_s$SEED.log" 2>&1
    good_export "$O/exports/$name.npz" "$STEPS" || stop "seed $SEED: no good export: $(tail -n 1 "$O/logs/export_s$SEED.log" | cut -c1-160)"
fi
rm -f "$A/runs/$RUN/resume.pt"
n=$(cat "$LOG" "$O"/logs/*_s"$SEED".log "$O/curves/s$SEED.json" | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true)
[ "$n" = 0 ] || stop "seed $SEED: the logs hold a subject ID ($n lines)"
echo $((used + SECONDS)) > "$O/DONE_s$SEED"
echo "$(date '+%F %T') JOB DONE seed $SEED, $((used + SECONDS)) s of graphics card in all"

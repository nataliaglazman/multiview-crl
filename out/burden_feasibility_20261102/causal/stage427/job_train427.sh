#!/bin/bash
# Stage 427 (rules: causal/stage427/NOTES.md) inside one Run:ai V100 of 32 GB: one seed. Stage 313's 1 mm autoencoder with 256 small matches answered by the scan's own unmoved picture.
#   bash out/burden_feasibility_20261102/stage427/job_train427.sh SEED
# Gate S (how strong the small matches pulled in stage 421's network of this seed); gate P (weight 0, the small matches computed all the same, gives the plain autoencoder's own first 500 steps); gate M
# (its memory, and its seconds a step: more than 3.0, or no room in the time left, and nothing is trained); the run (saved every 1,000 steps: a pod that starts again goes on from there); gate T; its
# codes at step 20,000. At most 61,200 s (17 hours) of a graphics card over all its starts. Written by make_job427.py.
# Always exits 0 (Run:ai would start the pod again); the last line says how it ended. The other S427_* shorten a test on made-up scans; no job sets them.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102
A=${S427_ADNI:-$D/adni} BANK=${S427_BANK:-$D/adni/bank_n4_192}
STEPS=${S427_STEPS:-20000} EVERY=${S427_EVERY:-2000} REBUILD=${S427_REBUILD:-500} LIMIT=${S427_LIMIT:-61200}
H=$D/stage427 O=$A/stage427
SEED=${1:?usage: job_train427.sh SEED}
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
case "$SEED" in 42|1|2) ;; *) stop "unsupported seed $SEED" ;; esac
export S421_BOXES=${S427_BOXFILE:-$D/stage421/boxes421.npz}
for pair in stage427/NOTES.md:8e62e834fd38 stage427/local427.py:8041e0b53235 stage427/warm.py:c12a65a660a3 stage427/whole427.py:ce784a1ef2d9 stage421/local421.py:9c544a9d9baa stage415/local415.py:97ef4359c192 stage276/warm.py:7722db0a2a5e stage276/export276.py:1e1537ea7743 stage90/adni_width.py:04369a9e05ec; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
[ "$(sha256sum "$S421_BOXES" | cut -c1-12)" = "${S427_BOXES_SHA:-c991a818952a}" ] || stop "other boxes than stage 212's at 1 mm"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 THREADS=8 PYTHONWARNINGS=ignore
SHIM=out/regional_pilot_20261028/shim:.
TRAIN_PATH=$H:$D/stage415:$D/stage90:$D:$SHIM
mkdir -p "$O"/{logs,ckpt,exports,curves,repeat} "$A"/{runs,logs,preempted}
gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | head -n 1)
echo "$(date '+%F %T') START stage 427, seed $SEED on $(hostname); gpu $gpu"
mem=$(sed -nE 's/.*, ([0-9]+) MiB.*/\1/p' <<< "$gpu"); [ -z "$mem" ] || [ "$mem" -ge 30000 ] || stop "seed $SEED: a card of $mem MiB is too small"
[ -e "$O/DONE_s$SEED" ] && { echo "$(date '+%F %T') JOB DONE seed $SEED (done before this start)"; exit 0; }
used=$(cat "$O/seconds_s$SEED" 2> /dev/null || echo 0); used=${used:-0}
left() { echo $((LIMIT - used - SECONDS)); }
(while sleep 10; do echo $((used + SECONDS)) > "$O/seconds_s$SEED.new" && mv "$O/seconds_s$SEED.new" "$O/seconds_s$SEED"; done) & clock=$!
trap 'kill $clock 2> /dev/null' EXIT
[ "$(left)" -gt 60 ] || stop "seed $SEED: its $LIMIT s of graphics card are used up"
S=adni_n4_192_codebatch_predict0_c512_20k_j3_aerecon5_scanonly_s$SEED      # the plain autoencoder (stages 313 and 344); gates P and T read its log and report
C=adni_n4_192_codebatch_predict0_small256w4_c512_20k_j3_aeenc5_scanonly_s$SEED      # stage 421's, gate S
RUN=adni_n4_192_codebatch_predict0_own256share_c512_20k_j3_aerecon5_scanonly_s$SEED
LOG=$A/logs/$RUN.log
FLAGS=(--pool tail --t1key t1 --real --jitter 3 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 512
    --code-batches "$REBUILD" --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual --resume --fifth-conv --seed "$SEED" --recon-only --one-scan-type-at-a-time)
trained() { grep -qax DONE "$1" 2> /dev/null && [ -e "$2/report.json" ]; }

passed() { [ -e "$1" ] && grep -q '"passes": true' "$1"; }
if ! passed "$O/share_s$SEED.json"; then
    PYTHONPATH=$H:$D/stage421:$D/stage415:$D/stage90:$D:$SHIM timeout "$(left)" python "$H/whole427.py" share "$A/runs/$C" "$O/share_s$SEED.json" > "$O/logs/share_s$SEED.log" 2>&1 || stop "seed $SEED: gate S: $(tail -n 1 "$O/logs/share_s$SEED.log" | cut -c1-200)"
fi
passed "$O/share_s$SEED.json" || stop "seed $SEED: gate S"
part=$(python -c "import json, sys; print(format(json.load(open(sys.argv[1]))['share'], '.6g'))" "$O/share_s$SEED.json") || stop "seed $SEED: no share"
SETTINGS="own scan, unmoved, share $part"
echo "$(date '+%F %T') gate S passes: the small matches' gradient at the code is held at $part times the main loss's"

old=$O/repeat/${RUN/_own256share_c512_20k_/_own256w0_c512_500_} oldlog=$O/logs/repeat_s$SEED.log
if ! grep -q '"passes": true' "$O/repeat_s$SEED.json" 2> /dev/null; then
    rm -rf "$old"
    PYTHONPATH=$TRAIN_PATH timeout "$(left)" python "$H/whole427.py" train w0 "$BANK" "$old" cold 500 500 "${FLAGS[@]}" > "$oldlog" 2>&1
    trained "$oldlog" "$old" || stop "seed $SEED: the repeat did not finish: $(tail -n 1 "$oldlog" | cut -c1-160)"
    said=$(PYTHONPATH=$TRAIN_PATH python "$H/whole427.py" same "$A/logs/$S.log" "$A/runs/$S/report.json" "$oldlog" "$O/repeat_s$SEED.json" 2>&1) || stop "seed $SEED: $said"
    echo "$(date '+%F %T') $said"
    pace=$(grep -a 's/step' "$oldlog" | tail -n 1 | grep -oE '[0-9.]+s/step' | tr -d 's/tep')
    echo "$(date '+%F %T') gate M: $pace s a step; $(grep -a '^most memory' "$oldlog")"
    python -c "import sys; sys.exit(float('$pace') > ${S427_SLOWEST:-3.0})" || stop "seed $SEED: gate M: $pace s a step is more than 3.0; nothing trained"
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
    else echo "$(date '+%F %T') $RUN on $(hostname) ($gpu): whole427.py train share=$part, stage427/warm.py $BANK cold $STEPS $EVERY ${FLAGS[*]}" > "$LOG"; fi
    PYTHONPATH=$TRAIN_PATH timeout "$(left)" python "$H/whole427.py" train "share=$part" "$BANK" "$A/runs/$RUN" cold "$STEPS" "$EVERY" "${FLAGS[@]}" >> "$LOG" 2>&1
done
for line in '^fifth convolution: the map is' '^input: the scan alone' '^small matches: 256 boxes, 64 channels at 8 mm, .* own scan, unmoved, share '; do
    grep -qaE "$line" "$LOG" || stop "seed $SEED: its log lacks: $line"
done
said=$(PYTHONPATH=$TRAIN_PATH python "$H/whole427.py" check "$A/runs/$RUN/report.json" "$LOG" "$A/runs/$S/report.json" "$SEED" "$STEPS" "$EVERY" "$SETTINGS" "$O/curves/s$SEED.json" 2>&1) || stop "seed $SEED: gate T: $said"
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
n=$(cat "$LOG" "$O"/logs/*_s"$SEED".log "$O/curves/s$SEED.json" "$O/repeat_s$SEED.json" "$O/share_s$SEED.json" | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true)
[ "$n" = 0 ] || stop "seed $SEED: the logs hold a subject ID ($n lines)"
echo $((used + SECONDS)) > "$O/DONE_s$SEED"
echo "$(date '+%F %T') JOB DONE seed $SEED, $((used + SECONDS)) s of graphics card in all"

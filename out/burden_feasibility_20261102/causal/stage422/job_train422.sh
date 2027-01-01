#!/bin/bash
# Stage 422 part B (rules: causal/stage422/RULES.md) inside one Run:ai V100 of 32 GB: one kind, seed 42.   bash out/burden_feasibility_20261102/stage422/job_train422.sh usual|auto
# Gate P (the saved partner's first steps again on the current scans), speed check, the run on bank_n4_192_aligned (saved every 1,000 steps: a pod that starts again goes on from there), gate T, its codes.
# Graphics card time is counted over all starts and stops at the cap. Exits 0 (Run:ai would start the pod again) except when an earlier start still holds the lock; the last line says how it ended. S422_* shorten a test on made-up scans; no job sets them.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102 KIND=${1:?usage: job_train422.sh usual|auto}
A=$D/adni H=$D/stage422 O=$D/adni/stage422
STEPS=${S422_STEPS:-20000} EVERY=${S422_EVERY:-2000} REBUILD=${S422_REBUILD:-500}
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
FLAGS=(--pool tail --t1key t1 --real --jitter 3 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 512
    --code-batches "$REBUILD" --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual --resume --fifth-conv --seed 42)
case "$KIND" in
    usual) LOSS=aeenc5 LIMIT=${S422_LIMIT:-25200} FIRST=${S422_FIRST:-500} ;;
    auto) LOSS=aerecon5 LIMIT=${S422_LIMIT:-43200} FIRST=${S422_FIRST:-200}; FLAGS+=(--recon-only --one-scan-type-at-a-time) ;;
    *) stop "unknown kind $KIND" ;;
esac
(cd "$H" && sha256sum -c --quiet train.sha256) || stop "changed files"
[ -s "$O/bank.json" ] && [ -s "$O/offsets.json" ] && [ -s "$O/agree.json" ] && [ -s "$A/bank_n4_192_aligned/bank_meta.json" ] || stop "the lined-up set or its checks are not there"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 THREADS=8 PYTHONWARNINGS=ignore
REST=$D/stage90:$D:out/regional_pilot_20261028/shim:.
mkdir -p "$O"/{logs,ckpt,exports,curves,repeat} "$A"/{runs,logs,preempted}
gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | head -n 1)
echo "$(date '+%F %T') START stage 422, $KIND on $(hostname); gpu $gpu"
exec 9> "$O/$KIND.lock"; flock -w "${S422_WAIT:-300}" 9 || { echo "$(date "+%F %T") another start of this job still holds the lock; Run:ai will try again"; exit 1; }
[ -e "$O/DONE_$KIND" ] && { echo "$(date '+%F %T') JOB DONE $KIND (done before this start)"; exit 0; }
mem=$(sed -nE 's/.*, ([0-9]+) MiB.*/\1/p' <<< "$gpu"); [ -z "$mem" ] || [ "$mem" -ge 30000 ] || stop "a card of $mem MiB is too small"
used=$(cat "$O/seconds_$KIND" 2> /dev/null || echo 0); used=${used:-0}
left() { echo $((LIMIT - used - SECONDS)); }
(exec 9>&-; while sleep 10; do echo $((used + SECONDS)) > "$O/seconds_$KIND.new" && mv "$O/seconds_$KIND.new" "$O/seconds_$KIND"; done) & clock=$!
trap 'kill $clock 2> /dev/null' EXIT
[ "$(left)" -gt 60 ] || stop "$KIND: its $LIMIT s of graphics card are used up"
TAIL=codebatch_predict0_c512_20k_j3_${LOSS}_scanonly_s42
OLD=adni_n4_192_$TAIL RUN=adni_n4_192aligned_$TAIL; LOG=$A/logs/$RUN.log
trained() { grep -qax DONE "$1" 2> /dev/null && [ -e "$2/report.json" ]; }
warm() { PYTHONPATH=$H/$KIND:$REST timeout --foreground "$(left)" python "$H/$KIND/warm.py" "$@"; }

if ! grep -q '"passes": true' "$O/repeat_$KIND.json" 2> /dev/null; then
    old=$O/repeat/$OLD oldlog=$O/logs/repeat_$KIND.log; rm -rf "$old"
    warm "$A/bank_n4_192" "$old" cold "$FIRST" "$FIRST" "${FLAGS[@]}" > "$oldlog" 2>&1
    trained "$oldlog" "$old" || stop "$KIND: the repeat did not finish: $(tail -n 1 "$oldlog" | cut -c1-200)"
    said=$(python "$H/check422.py" same "$KIND" "$A/logs/$OLD.log" "$A/runs/$OLD/report.json" "$oldlog" "$FIRST" "$O/repeat_$KIND.json" 2>&1) || stop "$KIND: $said"
    echo "$(date '+%F %T') $said"
    pace=$(grep -a 's/step' "$oldlog" | tail -n 1 | grep -oE '[0-9.]+s/step' | tr -d 's/tep')
    echo "$(date '+%F %T') speed: $pace s a step"
    python -c "import sys; sys.exit(float('$pace') * $STEPS + 600 > $(left))" || stop "$KIND: at $pace s a step the run does not fit the $(left) s left; nothing trained"
    rm -rf "$old"
fi

tries=0
until trained "$LOG" "$A/runs/$RUN"; do
    [ $tries -ge 2 ] && stop "$KIND: the trainer stopped twice: $(tail -n 1 "$LOG" | cut -c1-200)"
    [ "$(left)" -gt 60 ] || stop "$KIND: its $LIMIT s of graphics card are used up"
    tries=$((tries + 1))
    if [ -e "$A/runs/$RUN" ] && [ ! -e "$A/runs/$RUN/resume.pt" ]; then  # stopped before its first save
        P=$A/preempted/${RUN}_$(date +%m%d_%H%M%S); mkdir -p "$P"; mv "$A/runs/$RUN" "$P/"; [ -e "$LOG" ] && mv "$LOG" "$P/"
        echo "$(date '+%F %T') nothing saved yet: moved aside; training from step 0"
    fi
    if [ -e "$A/runs/$RUN/resume.pt" ]; then echo "$(date '+%F %T') going on after the last save" | tee -a "$LOG"
    else echo "$(date '+%F %T') $RUN on $(hostname) ($gpu): stage422/$KIND/warm.py $A/bank_n4_192_aligned cold $STEPS $EVERY ${FLAGS[*]}" > "$LOG"; fi
    warm "$A/bank_n4_192_aligned" "$A/runs/$RUN" cold "$STEPS" "$EVERY" "${FLAGS[@]}" >> "$LOG" 2>&1
done
for line in '^fifth convolution: the map is' '^input: the scan alone'; do grep -qaE "$line" "$LOG" || stop "$KIND: its log lacks: $line"; done
[ "$KIND" = usual ] || [ "$(grep -ac '^resumed after step' "$LOG")" = "$(grep -ac '^resumed the decoders too' "$LOG")" ] || stop "auto: a restart did not bring the decoders back"
said=$(python "$H/check422.py" run "$KIND" "$A/runs/$RUN/report.json" "$LOG" "$A/runs/$OLD/report.json" "$STEPS" "$EVERY" "$O/curves/$KIND.json" 2>&1) || stop "$KIND: gate T: $said"
echo "$(date '+%F %T') trained; $said"

# codes at the last step: this network on both sets, and the saved partner's on the lined-up set (cross-reading)
export_one() {  # RUN BANK NAME
    local f=$O/exports/$3.npz c=$O/ckpt/$3
    PYTHONPATH='' python "$H/good422.py" "$f" "$STEPS" 2> /dev/null && return
    rm -f "$f"; mkdir -p "$c"
    python "$H/check422.py" point "$A/runs/$1/report.json" "$A/$2" "$c/report.json"
    ln -sfn "$(realpath "$A/runs/$1")/model_$(printf %05d "$STEPS").pt" "$c/model.pt"
    PYTHONPATH=$D/stage276:$REST timeout --foreground "$(left)" python "$D/stage276/export276.py" "$O/exports" "$c" >> "$O/logs/export_$KIND.log" 2>&1
    PYTHONPATH='' python "$H/good422.py" "$f" "$STEPS" || stop "$KIND: no good codes: $3: $(tail -n 1 "$O/logs/export_$KIND.log" | cut -c1-200)"
}
export_one "$RUN" bank_n4_192_aligned "${KIND}_lined_on_lined"
export_one "$RUN" bank_n4_192 "${KIND}_lined_on_current"
export_one "$OLD" bank_n4_192_aligned "${KIND}_current_on_lined"
rm -f "$A/runs/$RUN/resume.pt"
n=$(cat "$LOG" "$O"/logs/*_"$KIND".log "$O/curves/$KIND.json" "$O/repeat_$KIND.json" | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true)
[ "$n" = 0 ] || stop "$KIND: the logs hold a subject ID ($n lines)"
echo $((used + SECONDS)) > "$O/DONE_$KIND"
echo "$(date '+%F %T') JOB DONE $KIND, $((used + SECONDS)) s of graphics card in all"

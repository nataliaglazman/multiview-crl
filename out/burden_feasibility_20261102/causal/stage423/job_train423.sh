#!/bin/bash
# Stage 423 (rules: causal/stage423/RULES.md) inside one Run:ai V100: one seed.   bash out/burden_feasibility_20261102/stage423/job_train423.sh 42|1|2
# Gate P (stage 333's network of this seed, first 500 steps again on the current 2 mm scans), speed check, the run on bank_n4_96_aligned by stage 333's programs (saved every 1,000 steps),
# gate T, its codes and the cross-reading. Graphics card time is counted over all starts and stops at the cap. Exits 0 except when an earlier start still holds the lock.
# S423_* shorten a test on made-up scans; no job sets them.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102 SEED=${1:-}
A=$D/adni H=$D/stage423 O=$D/adni/stage423
STEPS=${S423_STEPS:-20000} EVERY=${S423_EVERY:-2000} SAVE=${S423_SAVE:-1000} REBUILD=${S423_REBUILD:-500} FIRST=${S423_FIRST:-500} LIMIT=${S423_LIMIT:-3500}
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
case "$SEED" in 42|1|2) ;; *) stop "unsupported seed $SEED" ;; esac
(cd "$H" && sha256sum -c --quiet train.sha256) || stop "changed files"
[ -s "$O/bank.json" ] && [ -s "$O/agree.json" ] && [ -s "$A/bank_n4_96_aligned/bank_meta.json" ] || stop "the lined-up set or its checks are not there"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONWARNINGS=ignore
SHIM=out/regional_pilot_20261028/shim:.
export TRAIN_PATH=$D/stage301:$D/stage305:$D/stage90:$D:$SHIM
mkdir -p "$O"/{logs,ckpt,exports,curves,repeat} "$A"/{runs,logs,preempted}
gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | head -n 1)
echo "$(date '+%F %T') START stage 423, seed $SEED on $(hostname); gpu $gpu"
exec 9> "$O/s$SEED.lock"; flock -w 300 9 || { echo "$(date '+%F %T') another start of this job still holds the lock; Run:ai will try again"; exit 1; }
[ -e "$O/DONE_s$SEED" ] && { echo "$(date '+%F %T') JOB DONE seed $SEED (done before this start)"; exit 0; }
used=$(cat "$O/seconds_s$SEED" 2> /dev/null || echo 0); used=${used:-0}
left() { echo $((LIMIT - used - SECONDS)); }
(exec 9>&-; while sleep 10; do echo $((used + SECONDS)) > "$O/seconds_s$SEED.new" && mv "$O/seconds_s$SEED.new" "$O/seconds_s$SEED"; done) & clock=$!
trap 'kill $clock 2> /dev/null' EXIT
[ "$(left)" -gt 60 ] || stop "seed $SEED: its $LIMIT s of graphics card are used up"
TAIL=codebatch_predict0_c512_20k_j1p5_aeenc_scanonly_s$SEED
OLD=adni_n4_96_$TAIL RUN=adni_n4_96aligned_$TAIL; LOG=$A/logs/$RUN.log
FLAGS=(--pool tail --t1key t1 --real --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 512
    --code-batches "$REBUILD" --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual --seed "$SEED" --jitter 1.5 --resume-every "$SAVE")
trained() { grep -qax DONE "$1" 2> /dev/null && [ -e "$2/report.json" ]; }

if ! grep -q '"passes": true' "$O/repeat_s$SEED.json" 2> /dev/null; then
    old=$O/repeat/$OLD oldlog=$O/logs/repeat_s$SEED.log; rm -rf "$old"
    PYTHONPATH=$TRAIN_PATH timeout --foreground "$(left)" python "$D/stage333/whole333.py" train "$A/bank_n4_96" "$old" cold "$FIRST" "$FIRST" "${FLAGS[@]}" > "$oldlog" 2>&1
    trained "$oldlog" "$old" || stop "seed $SEED: the repeat did not finish: $(tail -n 1 "$oldlog" | cut -c1-200)"
    said=$(python "$H/check423.py" same usual "$A/logs/$OLD.log" "$A/runs/$OLD/report.json" "$oldlog" "$FIRST" "$O/repeat_s$SEED.json" 2>&1) || stop "seed $SEED: $said"
    echo "$(date '+%F %T') $said"
    pace=$(grep -a 's/step' "$oldlog" | tail -n 1 | grep -oE '[0-9.]+s/step' | tr -d 's/tep')
    echo "$(date '+%F %T') speed: $pace s a step"
    python -c "import sys; sys.exit(float('$pace') * $STEPS + 240 > $(left))" || stop "seed $SEED: at $pace s a step the run does not fit the $(left) s left; nothing trained"
    rm -rf "$old"
fi

tries=0
until trained "$LOG" "$A/runs/$RUN"; do
    [ $tries -ge 2 ] && stop "seed $SEED: the trainer stopped twice: $(tail -n 1 "$LOG" | cut -c1-200)"
    [ "$(left)" -gt 60 ] || stop "seed $SEED: its $LIMIT s of graphics card are used up"
    tries=$((tries + 1))
    HEADER="$(date '+%F %T') $RUN on $(hostname) ($gpu): stage333/whole333.py train, stage301/warm.py $A/bank_n4_96_aligned cold $STEPS $EVERY ${FLAGS[*]}" PYTHONPATH=$TRAIN_PATH PY=python \
        bash "$D/stage301/run_resumable.sh" "$LOG" "$A/runs/$RUN" "$A/preempted" -- \
        timeout --foreground "$(left)" python "$D/stage333/whole333.py" train "$A/bank_n4_96_aligned" "$A/runs/$RUN" cold "$STEPS" "$EVERY" "${FLAGS[@]}"
done
for line in '^whole scans, .* shifts of up to 1.5 voxels' '^input: the scan alone'; do grep -qaE "$line" "$LOG" || stop "seed $SEED: its log lacks: $line"; done
said=$(python "$H/check423.py" run usual "$A/runs/$RUN/report.json" "$LOG" "$A/runs/$OLD/report.json" "$STEPS" "$EVERY" "$O/curves/s$SEED.json" 2>&1) || stop "seed $SEED: gate T: $said"
echo "$(date '+%F %T') trained; $said"

export_one() {  # RUN BANK NAME
    local f=$O/exports/$3.npz c=$O/ckpt/$3
    PYTHONPATH='' python "$H/good423.py" "$f" "$STEPS" 2> /dev/null && return
    rm -f "$f"; mkdir -p "$c"
    python "$H/check423.py" point "$A/runs/$1/report.json" "$A/$2" "$c/report.json"
    ln -sfn "$(realpath "$A/runs/$1")/model_$(printf %05d "$STEPS").pt" "$c/model.pt"
    PYTHONPATH=$D/stage228:$D/stage90:$D:$SHIM timeout --foreground "$(left)" python "$D/stage228/export228.py" "$O/exports" "$c" >> "$O/logs/export_s$SEED.log" 2>&1
    PYTHONPATH='' python "$H/good423.py" "$f" "$STEPS" || stop "seed $SEED: no good codes: $3: $(tail -n 1 "$O/logs/export_s$SEED.log" | cut -c1-200)"
}
export_one "$RUN" bank_n4_96_aligned "lined_on_lined_s$SEED"
export_one "$RUN" bank_n4_96 "lined_on_current_s$SEED"
export_one "$OLD" bank_n4_96_aligned "current_on_lined_s$SEED"
rm -f "$A/runs/$RUN/resume.pt"
n=$(cat "$LOG" "$O"/logs/*_s"$SEED".log "$O/curves/s$SEED.json" "$O/repeat_s$SEED.json" | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true)
[ "$n" = 0 ] || stop "seed $SEED: the logs hold a subject ID ($n lines)"
echo $((used + SECONDS)) > "$O/DONE_s$SEED"
echo "$(date '+%F %T') JOB DONE seed $SEED, $((used + SECONDS)) s of graphics card in all"

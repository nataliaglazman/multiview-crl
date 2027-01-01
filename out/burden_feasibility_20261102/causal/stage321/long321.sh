#!/bin/bash
# Stage 321, longer runs (rules: NOTES.md, "Longer runs"): arm F at size r00, seeds 66 to 70, 40,000 steps, three at a time
# on the PC's GPU with three CPU threads each, then long321.py reads them -> long.txt. Start it once, after the user's yes:
#   S321_FAST=FOLDER setsid nohup bash out/burden_feasibility_20261102/causal/stage321/long321.sh > out/burden_feasibility_20261102/causal/stage321/long.log 2>&1 &
# FOLDER, on the system's fast disk, holds a checked copy of the second visits (4.2 GB) while the runs last: /data is one
# spinning disk, and the runs wait for it whenever the scans are not all in memory.
# Same trainer, wrapper and options as job_train.sh; --keep-checkpoints only saves copies. The networks go to /data, because
# the home disk is nearly full, with a link to each in runs/. A run that stops continues from its last save (20 tries).
# The PC has no swap and other sessions use it: a run starts only with 6 GB of memory free, and if memory runs out all the
# same, these runs are the first that the system stops (23 Dec 09:23: it did, with all five side by side).
# Since 23 Dec 16:59 the trainers keep the memory of a batch (two MALLOC settings, found by stage 326) in place of handing
# 100 MB back and asking for it again at every step: about three times faster, the same numbers (NOTES.md).
# The other S321_* shorten or redirect a test; the real start sets none of them.
set -uo pipefail
cd "$(dirname "$0")/../../../.." || exit 1
D=out/burden_feasibility_20261102
H=$D/causal/stage321 BANK=$D/bank_causal_nofield_fixedpos VISITS=/data/natalia/synthetic_banks/stage321
STEPS=${S321_STEPS:-40000} EVERY=${S321_EVERY:-2000} SAVE=${S321_SAVE:-1000} PAUSE=${S321_PAUSE:-120}
RUNS=${S321_RUNS:-$VISITS/runs_long} LOGS=${S321_LOGS:-$D/logs} LINKS=${S321_LINKS:-$D/runs} OUT=${S321_OUT:-$H}
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
FAST=${S321_FAST:-} SCANS=$VISITS
SEEDS="66 67 68 69 70" AT_ONCE=${S321_AT_ONCE:-3}
echo 600 > /proc/self/oom_score_adj
stop() { echo "$(date '+%F %T') LONG RUNS FAILED: $*"; exit 1; }
for pair in stage321/pair321.py:136014d2677e stage301/warm.py:74919e5963e4 stage301/run_resumable.sh:66e1cef73170 \
    stage301/resume301.py:da1d4f253b04; do
    [ "$(sha256sum "$D/causal/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>&1 | head -n 1)
case "$gpu" in *3090*) ;; *) stop "the GPU is $gpu, not the 3090" ;; esac
room() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n 1; }
need=$((AT_ONCE * 3900 + 1000))
[ "$(room)" -gt $need ] || echo "$(date '+%F %T') waiting: $(room) MiB free on the GPU, $AT_ONCE runs take $need"
until [ "$(room)" -gt $need ]; do sleep 20; done
memory() { awk '/^MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo; }
[ -s "$VISITS/READY321.json" ] || stop "the second visits are not all there"
[ "$(df --output=avail -k /data | tail -n 1)" -gt 5000000 ] || stop "less than 5 GB free on /data"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 PYTHONWARNINGS=ignore PY
export PYTHONPATH=$D/causal/stage301:$D:out/regional_pilot_20261028/shim:.
FLAGS=(--pool tail --t1key t1_04 --code-batches 500 --code-neighbours 31 --residual --jitter 2 --rotate 3
    --patch-weight 0 --content-units 10 --contrastive-loss-type infonce --predict-weight 1 --keep-checkpoints)
mkdir -p "$RUNS/aside" "$LOGS" || stop "no folder for the runs or logs"
if [ -n "$FAST" ]; then
    mkdir -p "$FAST/r00" && [ "$(df --output=avail -k "$FAST" | tail -n 1)" -gt 8000000 ] || stop "less than 8 GB free for the copy in $FAST"
    for f in train_t1_04 train_t1_04_res train_flair train_flair_res train_zc train_vox; do
        equal() { grep -q "\"r00/$f.npy\": \"$(sha256sum "$FAST/r00/$f.npy" | cut -d' ' -f1)\"" "$VISITS/READY321.json"; }
        [ -e "$FAST/r00/$f.npy" ] && equal && continue
        cp "$VISITS/r00/$f.npy" "$FAST/r00/" || stop "$f.npy was not copied"
        equal || stop "the copy of $f.npy differs"
    done
    SCANS=$FAST
    echo "$(date '+%F %T') the second visits are copied to $FAST, checksums equal"
fi
echo "$(date '+%F %T') START longer runs, F at r00, $STEPS steps, seeds $SEEDS, $AT_ONCE at a time, on $(hostname) ($gpu)"

one() {  # SEED
    local name log run tries=0 status=0
    name=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_visits_F_r00_codebatch_predict1_c10_40k_3090_s$1
    log=$LOGS/$name.log run=$RUNS/$name
    until grep -qax DONE "$log" 2> /dev/null && [ -e "$run/report.json" ]; do
        [ $tries -ge 20 ] && { echo "seed $1: the trainer stopped 20 times (last status $status)"; return 1; }
        [ $tries -gt 0 ] && { echo "$(date '+%F %T') seed $1: stopped with status $status, trying again"; sleep "$PAUSE"; }
        tries=$((tries + 1))
        until [ "$(memory)" -ge 6 ]; do sleep 20; done
        MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000 \
        HEADER="$(date '+%F %T') $name on $(hostname) ($gpu): pair321.py F r00, stage301/warm.py $BANK cold $STEPS $EVERY ${FLAGS[*]} --seed $1 --resume-every $SAVE" \
            bash "$D/causal/stage301/run_resumable.sh" "$log" "$run" "$RUNS/aside" -- \
            "$PY" "$H/pair321.py" F r00 "$SCANS" "$BANK" "$run" cold "$STEPS" "$EVERY" "${FLAGS[@]}" \
            --seed "$1" --resume-every "$SAVE"
        status=$?
    done
    [ -e "$LINKS/$name" ] || ln -s "$(realpath "$run")" "$LINKS/$name"
    echo "$(date '+%F %T') seed $1: done"
}

running=0
for seed in $SEEDS; do
    [ $running -lt "$AT_ONCE" ] || { wait -n; running=$((running - 1)); }
    one "$seed" &
    running=$((running + 1))
done
wait
[ "$(ls -d "$LINKS"/*_visits_F_r00_codebatch_predict1_c10_40k_3090_s*/report.json 2> /dev/null | wc -l)" = 5 ] || stop "not all five runs are done"
[ -z "$FAST" ] || rm -r "${FAST:?}/r00"
echo "$(date '+%F %T') all five trained; reading"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "$PY" "$H/long321.py" read --runs "$LINKS" --logs "$LOGS" --out "$OUT" --steps "$STEPS" || stop "the reading, or a gate"
echo "$(date '+%F %T') LONG RUNS READ"

#!/bin/bash
# Stage 352, part 1 on the PC (rules: NOTES.md): stage 302's arm Rr with --recon-only, seeds 6-15, 20,000 steps, then the scoring.
#   setsid nohup bash -c "$(cat sim352.sh)" $PWD/sim352.sh train score > sim.log 2>&1 < /dev/null &
#   DRY=1 bash sim352.sh train            prints the commands only
# The command is Rr's (stage 302's test302.sh) but for the bank's folder (the same scans, written again), the run's name, --recon-only and
# --resume-every 1000; the trainer is stage 301's copy. A stopped run goes on from its last save. Runs beside stage 351's chain: the
# file at_once says how many of these runs go side by side, need_gb how much memory must be free for the next one (both read before each start).
# Finished runs are skipped.
set -uo pipefail
cd "$(dirname "$0")/../../../.." || exit 1
D=out/burden_feasibility_20261102
S=$D/causal/stage352
PY=$HOME/miniconda3/envs/monai_env/bin/python
BASE=$D:out/regional_pilot_20261028/shim:.
WARM=$D/causal/stage301/warm.py
BANK=$D/bank_causal_nofield_fixedpos_s302a_cube_s352
STEM=ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s302a_cube_nb1999_codebatch_predict0_c8_20k_reconly
STEPS=${STEPS:-20000} EVERY=${EVERY:-2000} SAVE=${SAVE:-1000} RUNS=${RUNS:-$D/runs} LOGS=${LOGS:-$D/logs} SEEDS=${SEEDS:-6 7 8 9 10 11 12 13 14 15}
[ "${DRY:-0}" = 1 ] || { echo $$ > $S/sim.pid; echo 600 > /proc/self/oom_score_adj; }
say() { echo "$(date '+%F %T') $*"; }

command_of() { # SEED -> cmd
    cmd=("$PY" "$WARM" "$BANK" "$RUNS/${STEM}_s$1" cold "$STEPS" "$EVERY" --pool tail --t1key t1_04 --backbone ae --cut-residual
        --code-batches 500 --code-neighbours 1999 --jitter 2 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0
        --content-units 8 --seed "$1" --keep-checkpoints --recon-only --resume-every "$SAVE")
}
one() { # SEED
    local n=${STEM}_s$1 try cmd
    command_of "$1"
    for try in 1 2 3; do
        grep -qx DONE $LOGS/$n.log 2> /dev/null && [ -e $RUNS/$n/report.json ] && return 0
        HEADER="$(date '+%F %T') $n on $(hostname) ($GPU): stage 352, stage301/warm.py 74919e5963e4, ${cmd[*]:1}" PY=$PY \
            bash $D/causal/stage301/run_resumable.sh $LOGS/$n.log $RUNS/$n $S/aside -- "${cmd[@]}"
    done
    grep -qx DONE $LOGS/$n.log
}

train() {
    local s
    [ "$(sha256sum $WARM | cut -c1-12)" = 74919e5963e4 ] || { echo "stage 301's warm.py changed"; exit 1; }
    if [ "${DRY:-0}" = 1 ]; then for s in $SEEDS; do command_of $s; echo "${cmd[*]}"; done; return; fi
    grep -q '^CUBE MATCHES' $S/gates/cube.txt || { echo "the cube scans are not the checked ones"; exit 1; }
    export PYTHONPATH=$BASE PYTHONUNBUFFERED=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000
    GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
    for s in $SEEDS; do
        while [ "$(jobs -rp | wc -l)" -ge "$(cat $S/at_once)" ] || [ "$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)" -lt "$(cat $S/need_gb)" ] ||
            [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -lt 4000 ]; do sleep 20; done
        say "start seed $s"
        { one $s && say "seed $s done" || say "SEED $s FAILED"; } &
        sleep "${GAP:-60}"  # let it take its memory before the next is weighed
    done
    wait
    for s in $SEEDS; do grep -qx DONE $LOGS/${STEM}_s$s.log || { say "NOT FINISHED: seed $s"; exit 1; }; done
    say "TRAINED"
}

score() {
    export PYTHONPATH=$BASE OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
    $PY $S/read352.py settings || { say "THE SETTINGS CHECK FAILS"; exit 1; }
    mkdir -p $S/{bundles,logs,run,incube}
    local s n out
    for s in 6 7 8 9 10 11 12 13 14 15; do
        n=${STEM}_s$s
        [ -s $S/incube/s$s.json ] || PYTHONPATH=$D/causal/stage301:$BASE OMP_NUM_THREADS=4 $PY $S/incube352.py run $D/runs/$n $S/incube/s$s.json || { say "FAILED: the check inside the cube, seed $s"; exit 1; }
        out=$S/bundles/$n.npz
        [ -s $out ] || PYTHONPATH=$D/causal/stage267:$BASE OMP_NUM_THREADS=4 $PY $D/causal/stage302/bundle302.py $D/runs/$n $out > $S/logs/bundle_s$s.log 2>&1 || { say "FAILED: bundle seed $s"; exit 1; }
    done
    $PY $S/read352.py read --workers 6 > $S/logs/read.log 2>&1 || { say "FAILED: the read (logs/read.log)"; exit 1; }
    cat $S/run/read352.txt
    say "PART 1 READ"
}
for step in "$@"; do case $step in train) train ;; score) score ;; *) echo "unknown step $step"; exit 1 ;; esac; done

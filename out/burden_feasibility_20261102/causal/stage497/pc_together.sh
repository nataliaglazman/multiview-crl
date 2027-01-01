#!/bin/bash
# Stage 497, second part, on the lab PC, after pc497.sh has made the private folder.   bash pc_together.sh run [JOBS] | keep      W497=/dev/shm/stage497_trial: rehearsal
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd); cd "$S" || exit 1
PY=/home/ng24/miniconda3/envs/monai_env/bin/python W=${W497:-/dev/shm/stage497_private} IDS='[0-9]{3}_S_[0-9]{3,5}' J=${2:-12}
umask 077; ulimit -c 0
export S497_PRIVATE=$W OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 TMPDIR=$W/tmp JOBLIB_TEMP_FOLDER=$W/tmp
die() { echo "STOP: $*"; exit 1; }
case "$W" in *_trial) export S497_TRIAL=1;; *) unset S497_TRIAL;; esac
case "${1:-}" in
run)
    [ -n "${S497_TRIAL:-}" ] || sha256sum -c --quiet frozen_together.sha256 frozen.sha256 || die "a frozen file changed"
    [ -s "$W/local/lesions.npz" ] || die "the first part has not made its files"
    for step in "together497.py look $J" "together497.py show" "together497.py again 6"; do
        n=$(tr -c 'a-z0-9\n' _ <<< "$step"); [ -e "$W/logs/$n.done" ] && continue
        nice -n 10 "$PY" $step > "$W/logs/$n.log" 2>&1 || die "$step: $(tail -n 1 "$W/logs/$n.log" | cut -c1-300)"
        touch "$W/logs/$n.done"; echo "$(date '+%F %T') $step: $(tail -n 1 "$W/logs/$n.log" | cut -c1-300)"
    done;;
keep)
    n=$(cat "$W"/together*.json "$W"/together.txt "$W"/logs/together*.log | grep -a -c -E "$IDS"); [ "$n" = 0 ] || die "$n lines hold a subject ID"
    mkdir -p back; cp "$W"/together.json "$W"/together_again.json "$W"/together.txt back/ && ls back | tr '\n' ' ';;
*) die "run or keep";;
esac

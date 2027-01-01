#!/bin/bash
# Stage 497 on the lab PC (RULES.md): rows of people in this PC's memory only.   bash pc497.sh run [JOBS] | keep | wipe      W497=/dev/shm/stage497_trial: rehearsal, the lesion volumes given to other people
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd); cd "$S" || exit 1
PY=/home/ng24/miniconda3/envs/monai_env/bin/python W=${W497:-/dev/shm/stage497_private} FROM=${CODES:-/dev/shm/stage495_private/local} IDS='[0-9]{3}_S_[0-9]{3,5}' J=${2:-10}
umask 077; ulimit -c 0
export S497_PRIVATE=$W OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 TMPDIR=$W/tmp JOBLIB_TEMP_FOLDER=$W/tmp
die() { echo "STOP: $*"; exit 1; }
case "$W" in *_trial) export S497_TRIAL=1;; *) unset S497_TRIAL;; esac
case "${1:-}" in
run)
    [ -n "${S497_TRIAL:-}" ] || sha256sum -c --quiet frozen.sha256 || die "a frozen file changed"
    mkdir -p "$W"/{local,parts,tmp,logs}; chmod 700 "$W"
    for k in aligned answers one plain; do for s in 42 1 2; do [ -e "$W/local/${k}_$s.npz" ] || cp "$FROM/${k}_$s.npz" "$W/local/" || die "codes"; done; done
    for step in "nodes497.py people" "nodes497.py look $J" "nodes497.py show" "recount497.py 6"; do
        n=$(tr -c 'a-z0-9\n' _ <<< "$step"); [ -e "$W/logs/$n.done" ] && continue
        nice -n 10 "$PY" $step > "$W/logs/$n.log" 2>&1 || die "$step: $(tail -n 1 "$W/logs/$n.log" | cut -c1-300)"
        touch "$W/logs/$n.done"; echo "$(date '+%F %T') $step: $(tail -n 1 "$W/logs/$n.log" | cut -c1-260)"
    done;;
keep)
    n=$(cat "$W"/*.json "$W"/*.txt "$W"/logs/*.log | grep -a -c -E "$IDS"); [ "$n" = 0 ] || die "$n lines hold a subject ID"
    mkdir -p back; cp "$W"/{people,answer,again}.json "$W/answer.txt" back/ && ls back | tr '\n' ' ';;
wipe)
    case "$W" in /dev/shm/stage497_private|/dev/shm/stage497_trial) rm -rf -- "$W"; echo "deleted: $W";; *) die "not the private folder";; esac;;
*) die "run, keep or wipe";;
esac

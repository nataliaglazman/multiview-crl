#!/bin/bash
# Stage 495 on the lab PC (RULES.md): rows of people in this PC's memory only, deleted at the end.
#   bash pc495.sh codes   graphics card: the networks' codes and the formula's numbers from the scans on this PC
#   bash pc495.sh run     graphs, gates, second program, answer (processors only)
#   bash pc495.sh keep    group numbers and logs -> back/, if they hold no subject ID
#   bash pc495.sh wipe    deletes the private folder
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd); cd "$S" || exit 1
PY=/home/ng24/miniconda3/envs/monai_env/bin/python W=${W495:-/dev/shm/stage495_private} IDS='[0-9]{3}_S_[0-9]{3,5}' J=${S495_JOBS:-6}
umask 077; ulimit -c 0
export S495_PRIVATE=$W OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 TMPDIR=$W/tmp JOBLIB_TEMP_FOLDER=$W/tmp
die() { echo "STOP: $*"; exit 1; }
case "$W" in *stage495_trial*) export S489_TRIAL=1;; *) unset S489_TRIAL;; esac  # stage 489's program reads this name; the real folder never runs a rehearsal
say() { echo "$(date '+%F %T') $*" | tee -a "$W/job.log" | cut -c1-300; }
frozen() {
    [ -n "${S489_TRIAL:-}" ] && return 0
    sha256sum -c --quiet frozen.sha256 || die "a frozen file changed"
    for f in RULES.md known.json new495.py recount495.py answer495.py pc495.sh; do grep -q " $f$" frozen.sha256 || die "$f is not frozen"; done
}
step() {  # NAME COMMAND...: once; its log in logs/
    local n=$1; shift
    [ -e "$W/logs/$n.done" ] && return 0
    if "$@" > "$W/logs/$n.log" 2>&1; then touch "$W/logs/$n.done"; say "$n: $(tail -n 1 "$W/logs/$n.log")"; else say "$n FAILED: $(tail -n 1 "$W/logs/$n.log")"; return 1; fi
}
case "${1:-}" in
codes)
    frozen; mkdir -p "$W/logs" "$W/tmp" "$W/local" "$W/results" "$W/parts" || die "no private folder"; chmod 700 "$W"
    say "START stage 495 on $(hostname); rules sha256 $(sha256sum RULES.md | cut -c1-12)"
    export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6
    step codes nice -n 10 "$PY" new495.py "$([ -n "${S489_TRIAL:-}" ] && echo formula || echo codes)" || die "codes";;
run)
    frozen; mkdir -p "$W/logs" "$W/tmp"
    step look nice -n 10 "$PY" new495.py look "$J" || die look
    step words "$PY" answer495.py words || die words
    step again_numbers nice -n 10 "$PY" recount495.py numbers & step again_fit nice -n 10 env OMP_NUM_THREADS=1 "$PY" recount495.py fit || die again_fit
    wait; [ -e "$W/logs/again_numbers.done" ] || die again_numbers
    step again_graphs nice -n 10 "$PY" recount495.py graphs || die again_graphs
    step compare "$PY" recount495.py compare || die compare
    step answer "$PY" answer495.py show || die answer
    say "$(head -n 1 "$W/answer.txt")"; say "JOB DONE";;
keep)
    B=${B495:-$S/back}; mkdir -p "$B/again" "$B/logs"; cd "$W" || exit 1
    n=$(cat *.json *.txt again/*.json logs/*.log job.log 2> /dev/null | grep -a -c -E "$IDS"); [ "$n" = 0 ] || die "$n lines hold a subject ID, nothing kept"
    "$PY" - *.json again/*.json <<'END' || die "a list as long as a group of people, nothing kept"
import json, sys
SIZES = {982, 710, 272, 783, 500, 1055, 1121, 1552, 218, 217, 786, 785}
def walk(x, at):
    if isinstance(x, (list, dict)):
        if len(x) in SIZES: sys.exit(f"{at}: {len(x)} entries")
        for k, v in (x.items() if isinstance(x, dict) else enumerate(x)): walk(v, f"{at}/{k}")
for f in sys.argv[1:]: walk(json.load(open(f)), f)
END
    cp *.json answer.txt job.log "$B/"; cp again/*.json "$B/again/"; cp logs/*.log "$B/logs/"
    echo "kept: $(find "$B" -type f | wc -l) files, $(du -sh "$B" | cut -f1), no subject ID";;
wipe)
    case "$W" in /dev/shm/stage495_private*|/dev/shm/stage495_trial*) ;; *) die "not the private folder";; esac
    rm -rf -- "$W"; [ ! -e "$W" ] && echo "deleted: $W";;
*) die "codes, run, keep or wipe";;
esac

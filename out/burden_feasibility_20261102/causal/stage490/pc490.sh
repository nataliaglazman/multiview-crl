#!/bin/bash
# Stage 490 on the lab PC (RULES.md): codes in this PC's memory only, deleted at the end.
#   bash pc490.sh codes   graphics card: 17 networks' codes of the scans on this PC; the scanner models
#   bash pc490.sh run     the two parts, what they hold, second program, gates, answer (processors only)
#   bash pc490.sh keep    group numbers and logs -> back/, if they hold no subject ID
#   bash pc490.sh wipe    deletes the private folder
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd); cd "$S" || exit 1
PY=/home/ng24/miniconda3/envs/monai_env/bin/python W=${W490:-/dev/shm/stage490_private} IDS='[0-9]{3}_S_[0-9]{3,5}' J=${S490_JOBS:-14}
umask 077; ulimit -c 0
export S490_PRIVATE=$W OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 TMPDIR=$W/tmp JOBLIB_TEMP_FOLDER=$W/tmp
die() { echo "STOP: $*"; exit 1; }
case "$W" in *_trial*) export S490_TRIAL=1 S489_TRIAL=1;; *) unset S490_TRIAL S489_TRIAL;; esac  # the real folder never runs a rehearsal
say() { echo "$(date '+%F %T') $*" | tee -a "$W/job.log" | cut -c1-300; }
frozen() { sha256sum -c --quiet frozen.sha256 || die "a frozen file changed"; for f in RULES.md known.json labels490.py recount490.py answer490.py pc490.sh; do grep -q " $f$" frozen.sha256 || die "$f is not frozen"; done; }
step() {  # NAME COMMAND...: once; its log in logs/
    local n=$1; shift
    [ -e "$W/logs/$n.done" ] && return 0
    if "$@" > "$W/logs/$n.log" 2>&1; then touch "$W/logs/$n.done"; say "$n: $(tail -n 1 "$W/logs/$n.log")"; else say "$n FAILED: $(tail -n 1 "$W/logs/$n.log")"; return 1; fi
}
[ -n "${S490_TRIAL:-}" ] || case "${1:-}" in codes|run) frozen;; esac
case "${1:-}" in
codes)
    mkdir -p "$W/logs" "$W/tmp" || die "no private folder"; chmod 700 "$W"
    say "START stage 490 on $(hostname); rules sha256 $(sha256sum RULES.md | cut -c1-12)"
    step scanner "$PY" labels490.py scanner & one=$!
    OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6 step codes "$PY" labels490.py codes || die codes
    wait $one || die scanner;;
run)
    mkdir -p "$W/logs" "$W/tmp"
    step split nice -n 5 "$PY" labels490.py split || die split
    step look nice -n 5 "$PY" labels490.py look "$J" || die look
    step words "$PY" answer490.py words || die words
    OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 step again nice -n 5 "$PY" recount490.py all || die again
    step compare "$PY" recount490.py compare || die compare
    step answer "$PY" answer490.py show || die answer
    say "$(head -n 1 "$W/answer.txt")"; say "JOB DONE";;
keep)
    B=${B490:-$S/back}; mkdir -p "$B/again" "$B/logs"; cd "$W" || exit 1
    n=$(cat *.json *.txt again/*.json logs/*.log job.log 2> /dev/null | grep -a -c -E "$IDS"); [ "$n" = 0 ] || die "$n lines hold a subject ID, nothing kept"
    "$PY" - *.json again/*.json <<'END' || die "a list as long as a group of people, nothing kept"
import json, sys
SIZES = {982, 710, 272, 783, 500, 1121, 1552, 218, 217, 786, 785, 54, 55}
def walk(x, at):
    if isinstance(x, (list, dict)):
        if len(x) in SIZES: sys.exit(f"{at}: {len(x)} entries")
        for k, v in (x.items() if isinstance(x, dict) else enumerate(x)): walk(v, f"{at}/{k}")
for f in sys.argv[1:]: walk(json.load(open(f)), f)
END
    cp *.json answer.txt job.log "$B/"; cp again/*.json "$B/again/"; cp logs/*.log "$B/logs/"
    echo "kept: $(find "$B" -type f | wc -l) files, $(du -sh "$B" | cut -f1), no subject ID";;
wipe)
    case "$W" in /dev/shm/stage490_private|/dev/shm/stage490_trial*) ;; *) die "not the private folder";; esac
    rm -rf -- "$W"; [ ! -e "$W" ] && echo "deleted: $W";;
*) die "codes, run, keep or wipe";;
esac

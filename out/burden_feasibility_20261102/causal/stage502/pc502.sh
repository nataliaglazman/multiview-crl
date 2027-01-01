#!/bin/bash
# Stage 502 on the lab PC (RULES.md): rows of people in this PC's memory only, deleted at the end. No training.
#   bash pc502.sh made     vectors and landscapes: the formula, and the second program's (processors)
#   bash pc502.sh real     real and simulated scans: the formula (card and processors); beside "made"
#   bash pc502.sh score    after both: readings, graphs, second program, answer
#   bash pc502.sh keep     group numbers and logs -> back/, if they hold no subject ID
#   bash pc502.sh wipe     deletes the private folder
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd); cd "$S" || exit 1
PY=/home/ng24/miniconda3/envs/monai_env/bin/python W=${W502:-/dev/shm/stage502_private} IDS='[0-9]{3}_S_[0-9]{3,5}' J=${S502_JOBS:-6}
umask 077; ulimit -c 0
export S502_PRIVATE=$W OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 TMPDIR=$W/tmp JOBLIB_TEMP_FOLDER=$W/tmp
unset S489_TRIAL
die() { echo "STOP: $*"; exit 1; }
say() { echo "$(date '+%F %T') $*" | tee -a "$W/job.log" | cut -c1-300; }
sha256sum -c --quiet frozen.sha256 || die "a frozen file changed"
for f in RULES.md known.json free502.py recount502.py answer502.py pc502.sh; do grep -q " $f$" frozen.sha256 || die "$f is not frozen"; done
mkdir -p "$W/logs" "$W/tmp" "$W/local" "$W/parts" "$W/parts1" "$W/parts2" "$W/again" || die "no private folder"; chmod 700 "$W"
step() {  # NAME THREADS COMMAND...: once; its log in logs/
    local n=$1 t=$2; shift 2
    [ -e "$W/logs/$n.done" ] && return 0
    if OMP_NUM_THREADS=$t OPENBLAS_NUM_THREADS=$t MKL_NUM_THREADS=$t nice -n 10 "$PY" "$@" > "$W/logs/$n.log" 2>&1; then touch "$W/logs/$n.done"; say "$n: $(tail -n 1 "$W/logs/$n.log")"; else say "$n FAILED: $(tail -n 1 "$W/logs/$n.log")"; return 1; fi
}
case "${1:-}" in
made)
    say "START part 2 on $(hostname); rules sha256 $(sha256sum RULES.md | cut -c1-12)"
    step vectors 1 free502.py vectors "$J" && step scenes 1 free502.py scenes "$J" || die "part 2"
    step again_vectors 1 recount502.py vectors || die again_vectors
    step again_scenes 1 recount502.py scenes "$J" || die again_scenes
    say "LANE made DONE";;
real)
    say "START part 1 on $(hostname); rules sha256 $(sha256sum RULES.md | cut -c1-12)"
    step usual 2 free502.py usual || die usual
    for v in V1 P1 S1 P2 S2 P3 S3; do step "fit_$v" 3 free502.py fit "$v" || die "fit $v"; done
    for v in V1 P1 P2 P3; do step "simulated_$v" 3 free502.py simulated "$v" || die "simulated $v"; done
    step again_simulated 1 recount502.py simulated 3 || die again_simulated
    say "LANE real DONE";;
score)
    step readings 2 free502.py readings || die readings
    step codes 1 free502.py codes "$J" || die codes
    step look 1 free502.py look "$J" || die look
    step words 1 answer502.py words || die words
    step again_numbers 1 recount502.py numbers "$J" || die again_numbers
    step again_V1 2 recount502.py real V1 "$J" && step again_S1 2 recount502.py real S1 "$J" || die again_real
    step again_graphs 1 recount502.py graphs 4 && step again_measures 1 recount502.py measures "$J" || die again_scores
    step compare 1 recount502.py compare || die compare
    step answer 1 answer502.py show || die answer
    say "$(head -n 1 "$W/answer.txt")"; say "JOB DONE";;
keep)
    B=$S/back; mkdir -p "$B/logs"; cd "$W" || exit 1
    n=$(cat answer.* again.json parts1/*.json parts2/*.json logs/*.log job.log 2> /dev/null | grep -a -c -E "$IDS"); [ "$n" = 0 ] || die "$n lines hold a subject ID, nothing kept"
    "$PY" - answer.json again.json parts1/*.json <<'END' || die "a list as long as a group of people, nothing kept"
import json, sys
SIZES = {982, 710, 272, 783, 500, 1055, 1121, 1552, 218, 217, 786, 785}
def walk(x, at):
    if isinstance(x, (list, dict)):
        if len(x) in SIZES: sys.exit(f"{at}: {len(x)} entries")
        for k, v in (x.items() if isinstance(x, dict) else enumerate(x)): walk(v, f"{at}/{k}")
for f in sys.argv[1:]: walk(json.load(open(f)), f)
END
    cp answer.json answer.txt again.json job.log "$B/"; cp logs/*.log "$B/logs/"
    echo "kept: $(find "$B" -type f | wc -l) files, $(du -sh "$B" | cut -f1), no subject ID";;
wipe)
    case "$W" in /dev/shm/stage502_private*) ;; *) die "not the private folder";; esac
    rm -rf -- "$W"; [ ! -e "$W" ] && echo "deleted: $W";;
*) die "made, real, score, keep or wipe";;
esac

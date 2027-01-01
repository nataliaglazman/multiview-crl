#!/bin/bash
# Two-visit check (rules: RULES.md beside this file): the one processor job, 16 cores, no graphics card, nothing is trained.   bash out/burden_feasibility_20261102/stageN/job_visits.sh
# Works from the folder it lies in (stageN); rows of people stay in adni/stageN on the cluster. At most 60 minutes over all its starts. Always exits 0 (a non-zero exit makes Run:ai start the pod again), so a
# failed check is never tried again; a pod that was moved goes on with the pieces that are done. The score is opened only after checks 1, 2 and 3.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
export D=out/burden_feasibility_20261102
N=$(basename "$(dirname "$(readlink -f "$0")")")
export A=$D/adni O=$D/adni/$N H=$D/$N
JOBS=${JOBS:-8} CAP=${CAP:-3600}
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; [ -d "$O" ] && touch "$O/FAILED"; kill "${clock:-0}" 2> /dev/null; exit 0; }
clean() { # refuse an output that names a person
    local n; n=$(cat "$@" 2> /dev/null | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true)
    [ "$n" = 0 ] || stop "an output holds a subject ID ($n lines)"
}
[[ "$N" =~ ^stage[0-9]+$ ]] || stop "this is still the draft: no stage number"
mkdir -p "$O/logs" || stop "no folder"
[ -e "$O/FAILED" ] && { echo "$(date '+%F %T') JOB FAILED before; not tried again"; exit 0; }
[ -e "$O/result.json" ] && { echo "$(date '+%F %T') JOB DONE before"; exit 0; }
(cd "$H" && sha256sum -c --quiet tested.sha256) || stop "a frozen file changed"
(cd "$D" && sha256sum -c --quiet "$N/older.sha256") || stop "an older program or table is not the checked one"
used=$(cat "$O/seconds" 2> /dev/null || echo 0); SECONDS=0
main=$$
(while sleep 5; do s=$((used + SECONDS)); echo "$s" > "$O/seconds.new" && mv "$O/seconds.new" "$O/seconds"
    if [ "$s" -gt "$CAP" ]; then echo "$(date '+%F %T') JOB FAILED: over $CAP s"; touch "$O/FAILED"; pkill -P "$main" python; exit; fi; done) & clock=$!
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000  # keeps freed memory for the next piece; speed only
export PYTHONPATH=$H:$D/stage432:$D/stage384:$D/stage260:$D/stage251:$D/stage187:$D/stage90:$D:out/regional_pilot_20261028/shim:.
echo "$(date '+%F %T') START $N on $(hostname); rules sha256 $(sha256sum "$H/RULES.md" | cut -c1-64)"
step() { # NAME LAST_LINE COMMAND...
    local name=$1 last=$2; shift 2
    [ -e "$O/FAILED" ] && exit 0
    python "$@" > "$O/logs/$name.log" 2>&1 && grep -q "^$last" "$O/logs/$name.log" || { [ -e "$O/FAILED" ] && exit 0; stop "$name: $(tail -n 1 "$O/logs/$name.log" | cut -c1-250)"; }
    clean "$O/logs/$name.log"
    echo "$(date '+%F %T') $name: $(tail -n 1 "$O/logs/$name.log" | cut -c1-600)"
}
step people PEOPLE "$H/export_visits.py" people "$O" --adni "$A"
step codes "EXPORT COMPLETE" "$H/export_visits.py" codes "$O" --adni "$A" --jobs "$JOBS"
step read "READ COMPLETE" "$H/score_visits.py" read "$O" --jobs "$JOBS"
step checks "CHECK 2 PASSES" "$H/score_visits.py" checks "$O"
step seal SEALED "$H/score_visits.py" seal "$O"
step second "SECOND PROGRAM DONE" "$H/recount_visits.py" "$O" --jobs "$JOBS"
step open OPENED "$H/score_visits.py" open "$O"
clean "$O"/{people,checks,result}.json "$O/result.txt"
kill "$clock" 2> /dev/null
echo "$(date '+%F %T') JOB DONE, $((used + SECONDS)) s in all"

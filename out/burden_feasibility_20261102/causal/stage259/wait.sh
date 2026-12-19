#!/bin/bash
# Stage 259 (rules in causal/stage259/NOTES.md): follows the A100 jobs, polling every 10 minutes.
#   bash causal/stage259/wait.sh         until all 90 blocks log DONE; then copies them back and starts score.sh
#   bash causal/stage259/wait.sh copy    copies the blocks that are finished now, their logs and the job records, and ends
# Each poll is one ssh call (a poll that fails is skipped, so a dropped connection ends nothing). It prints the blocks
# finished (in all and per seed), each job's phase and how often its pod has started (more than once: Run:ai moved it,
# or the pod failed), and the newest step line. The first time a block's log reaches step 50 it prints that block's
# prediction loss beside the last value of the run before (a carried start keeps it; a plain restart about doubles it).
# It ends when all 90 blocks are DONE; on a traceback; when the jobs have ended (Run:ai: every job log says so; CREATE:
# no job named s259-c runs or waits, on two polls in a row); or when no block log has changed for QUIET minutes
# (default 600: a moved job can wait hours for an A100) on two polls in a row.
# Run:ai's phase is only printed: it can say Failed for a running job (2 Dec, burden-s106).
# Where the run is comes from cluster.env (CREATE since 19 Dec 01:06; the first 16 blocks were trained on Run:ai).
# Copied back per block: model.pt and report.json (carry.pt, the optimiser's state, stays on the cluster).
# HOST=local R=<folder> reads a stand-in on this machine (the test).
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$(dirname "$0")/../../../.."
D=${PC:-out/burden_feasibility_20261102}
S=${NOTES:-$D/causal/stage259}
. "$HERE/cluster.env" # HOST, R, SSH_EXTRA, TAGS: where the run is (CREATE since 19 Dec)
P=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_n20k_abl_codebatch_predict1_c8_20k_a100
B="${P}_to*k_s*"
QUIET=${QUIET:-600}
# shellcheck disable=SC2086
remote() { if [ "$HOST" = local ]; then bash -c "$1"; else ssh -o BatchMode=yes -o ConnectTimeout=30 $SSH_EXTRA "$HOST" "$1"; fi; }
fetch() { # FILE... FOLDER, the files given relative to $R
    local to=${*: -1} f
    for f in "${@:1:$#-1}"; do
        if [ "$HOST" = local ]; then cp "$R/$f" "$to/"; else scp -q -o BatchMode=yes $SSH_EXTRA "$HOST:$R/$f" "$to/"; fi
    done
}
phases() { # what the cluster says of the jobs; only printed
    local t
    case "$HOST" in
        local) echo local ;;
        create) remote "squeue -h -u \$USER -n s259-c -o '%T %N, %L left'" 2> /dev/null | tr '\n' ';' ;;
        *)
            for t in $TAGS; do
                remote "runai training standard describe burden-s259-$t --project nglazman 2> /dev/null | awk '/^Phase:/{print \$2}'"
            done | tr '\n' ' '
            ;;
    esac
}
copy_back() {
    local n
    mkdir -p "$S/logs" "$D/logs" "$D/runs"
    for n in $(remote "cd $R/logs && grep -lax DONE $B.log 2> /dev/null" | sed 's/\.log$//'); do
        if [ ! -s "$D/runs/$n/model.pt" ]; then
            mkdir -p "$D/runs/$n"
            fetch "runs/$n/model.pt" "runs/$n/report.json" "$D/runs/$n"
        fi
        fetch "logs/$n.log" "$D/logs"
    done
    for tag in a b c; do
        fetch "logs/stage259_$tag.log" "$S/logs" 2> /dev/null
    done
    case "$HOST" in
        local) ;;
        create) # each CREATE job's own output (node, GPU, preflight) and the scheduler's record of the jobs
            for n in $(remote "cd $R/logs && ls stage259_create_*.out 2> /dev/null"); do
                fetch "logs/$n" "$S/logs" 2> /dev/null
            done
            remote "sacct -n -X --name=s259-c -S 2026-12-19 -o jobid,state,start,end,elapsed,nodelist%30" > "$S/logs/create_sacct.txt" 2> /dev/null
            ;;
        *)
            for tag in $TAGS; do
                remote "runai training standard describe burden-s259-$tag --project nglazman 2>&1" > "$S/logs/describe_$tag.txt"
            done
            ;;
    esac
    echo "$(date +%H:%M) on the PC: $(ls -d "$D"/runs/$B 2> /dev/null | wc -l) of 90 blocks"
}
# One poll, run on the cluster: key=value lines, the last one ok=1.
POLL='cd '$R'/logs 2> /dev/null || exit 3
echo "per_seed=$(for s in 6 7 8 9 10 11 12 13 14 15; do grep -lax DONE '$P'_to*k_s$s.log 2> /dev/null | wc -l; done | tr "\n" " ")"
echo "errors=$(cat '$B'.log 2> /dev/null | grep -ac Traceback)"
echo "started=$(ls '$B'.log 2> /dev/null | wc -l)"
echo "fresh=$(find . -maxdepth 1 -name "'$B'.log" -mmin -'$QUIET' 2> /dev/null | wc -l)"
echo "pods=$(for t in '$TAGS'; do grep -c "stage 259 job on" stage259_$t.log 2> /dev/null || true; done | tr "\n" " ")"
echo "ended=$(for t in '$TAGS'; do tail -1 stage259_$t.log 2> /dev/null | grep -c "stage 259 job ended"; done | tr "\n" " ")"
q=$(squeue -h -u "$USER" -n s259-c -o "%T" 2> /dev/null) && echo "queue=$(echo "${q:-none}" | tr "\n" " ")"
f=$(ls -t '$B'.log 2> /dev/null | head -1)
[ -z "$f" ] || echo "newest=${f#'$P'_} $(grep -a "^step" "$f" | tail -1 | cut -c1-44)"
echo ok=1'
# On the cluster: one line per block whose log has reached step 50: NAME FIRST BEFORE
STARTS='cd '$R'/logs && for f in '$B'.log; do [ -f "$f" ] || continue
    first=$(grep -a "^step    50 global" "$f" | tail -1 | sed "s/.*predict \([0-9.]*\).*/\1/"); [ -n "$first" ] || continue
    from=$(grep -a "^carried from" "$f" | tail -1 | sed "s/^carried from \([^:]*\):.*/\1/")
    before=$(grep -a "^step 20000 global" "$from.log" 2> /dev/null | tail -1 | sed "s/.*predict \([0-9.]*\).*/\1/")
    echo "${f%.log} $first ${before:-unknown}"; done'
value() { sed -n "s/^$1=//p" <<< "$poll" | head -1; }
if [ "${1:-}" = copy ]; then copy_back; exit 0; fi
[ $# = 0 ] || { echo "usage: wait.sh [copy]"; exit 1; }
seen=" "
quiet=0
idle=0
while true; do
    poll=$(remote "$POLL" 2> /dev/null)
    if ! grep -qx 'ok=1' <<< "$poll"; then
        echo "$(date '+%d %b %H:%M') the poll did not come back whole; trying again"
        sleep "${EVERY:-600}"
        continue
    fi
    per_seed=$(value per_seed)
    done_n=$(tr ' ' '\n' <<< "$per_seed" | awk '{n += $1} END {print n + 0}')
    errors=$(value errors) started=$(value started) fresh=$(value fresh) ended=$(value ended)
    echo "$(date '+%d %b %H:%M') $done_n of 90 blocks DONE (per seed: $per_seed); ${errors:-0} tracebacks; phases" \
        "$(phases); job starts $(value pods); newest: $(value newest)"
    while read -r name first before; do
        [ -n "$name" ] || continue
        case "$seen" in *" $name "*) continue ;; esac
        seen="$seen$name "
        echo "   start of ${name#${P}_}: prediction loss $first over its first 50 steps; the run before ended at $before"
    done <<< "$(remote "$STARTS" 2> /dev/null)"
    [ "$done_n" = 90 ] && break
    [ "${errors:-0}" -gt 0 ] && { echo "a block raised a traceback"; break; }
    if [ "$HOST" = create ]; then
        if [ "$(value queue)" = "none " ]; then idle=$((idle + 1)); else idle=0; fi
        [ "$idle" -ge 2 ] && { echo "no CREATE job runs or waits, on two polls in a row, with $done_n of 90 blocks"; break; }
    elif [ "$ended" = "$(for _ in $TAGS; do printf '1 '; done)" ]; then
        echo "the jobs have ended with $done_n of 90 blocks"
        break
    fi
    if [ "${started:-0}" -gt 0 ] && [ "${fresh:-0}" = 0 ]; then quiet=$((quiet + 1)); else quiet=0; fi
    [ "$HOST" = create ] && quiet=0 # there the queue says whether a job still runs or waits (the rule above)
    [ "$quiet" -ge 2 ] && { echo "no block log changed for $QUIET minutes, on two polls in a row"; break; }
    sleep "${EVERY:-600}"
done
copy_back
if [ "$(ls -d "$D"/runs/$B 2> /dev/null | wc -l)" = 90 ]; then
    bash "$S/score.sh"
else
    echo "not scoring: rule R259 needs all nine blocks of all ten seeds (see the job logs in $S/logs)"
fi

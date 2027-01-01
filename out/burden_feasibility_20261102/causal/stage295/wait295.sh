#!/bin/bash
# Stage 295 (rules in causal/stage295/NOTES.md): watches the Run:ai jobs, polling every 10 minutes (EVERY seconds).
# Run detached; the PID goes to wait.pid and the lines to wait.log.
#   bash causal/stage295/wait295.sh a10 a20 a40
# Each poll prints: runs whose log ends in DONE; tracebacks; START lines in the jobs' own logs (twelve jobs make
# twelve; more means the scheduler stopped a job and started it again, and its unfinished runs began at step 0); the
# jobs' states by `runai ... list`. Neither list nor describe is trusted (21 Dec: a job training on an A100 was
# "workload not found" and absent from the list), so the run logs decide. It ends when every run is DONE, on a
# traceback, after MAXH hours (default 60), or when all of this holds three polls in a row: every job has started at
# least once, no run log changed for QUIET minutes (default 360; 90 until 21 Dec 22:20), and the list shows no job of this stage running or
# waiting. Then it copies the finished runs,
# their logs and the jobs' logs back (names checked new by submit295.sh), compares each model.pt's checksum, saves
# each job's eviction events, and, if every run is back and score295.sh exists, starts it.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage295
HOST=${HOST:-aicheadnode}
R=/nfs/home/nglazman/crl-2/multiview-crl/$D
echo $$ > $S/wait.pid
[ $# -gt 0 ] || { echo "name the banks: a10 a20 a40"; exit 1; }
remote() { ssh -o BatchMode=yes -o ConnectTimeout=30 "$HOST" "$@"; }
names=()
for letter in "$@"; do for units in 8 10; do for s in 6 7 8 9 10 11 12 13 14 15; do
    names+=("ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_s295${letter}_abl_codebatch_predict1_c${units}_20k_a100_s$s")
done; done; done
total=${#names[@]}
jobs_n=$(( $# * 4 ))
QUIET=${QUIET:-360}
began=$(date +%s)
mkdir -p $S/logs
idle=0
while true; do
    report=$(remote "cd $R/logs 2> /dev/null && done_n=0 && tb=0 && for n in ${names[*]}; do
            [ -f \$n.log ] || continue
            [ \"\$(tail -c 300 \$n.log | tr -d '\\0' | tail -1)\" = DONE ] && done_n=\$((done_n + 1))
            grep -qa Traceback \$n.log && tb=\$((tb + 1))
        done; echo \"\$done_n \$tb \$(cat stage295_*.log 2> /dev/null | grep -ac ' START ') \$(grep -al ' START ' stage295_*.log 2> /dev/null | wc -l)\"" 2> /dev/null)
    read -r done_n tb starts started <<< "${report:-? ? ? ?}"
    list=$(remote "runai training standard list --project nglazman --page-size 300 2> /dev/null" | grep -a 'burden-s295-' || true)
    states=$(awk '{print $4}' <<< "$list" | sort | uniq -c | awk '{printf "%s %s, ", $1, $2}')
    live=$(grep -cE 'Running|Pending|Creating|Initializing' <<< "$list" || true)
    fresh=$(remote "find $R/logs -name '*fixedpos_s295*' -mmin -$QUIET 2> /dev/null | head -1")
    echo "$(date '+%F %H:%M') $done_n of $total DONE; tracebacks $tb; job starts $starts ($started of $jobs_n jobs have started); jobs listed: ${states:-none}"
    [ "$done_n" = "$total" ] && break
    [ "$tb" != "?" ] && [ "$tb" -gt 0 ] && { echo "a run raised a traceback"; break; }
    if [ "$started" != "?" ] && [ "$started" -ge "$jobs_n" ] && [ -z "$fresh" ] && [ "${live:-0}" = 0 ]; then
        idle=$((idle + 1))
    else
        idle=0
    fi
    [ $idle -ge 3 ] && { echo "every job started, no run log changed for $QUIET minutes, none listed as live: runs are missing"; break; }
    [ $(( ($(date +%s) - began) / 3600 )) -ge "${MAXH:-60}" ] && { echo "stopped after ${MAXH:-60} hours"; break; }
    sleep "${EVERY:-600}"
done
back=0
for n in "${names[@]}"; do
    if [ "$(remote "tail -c 300 $R/logs/$n.log 2> /dev/null | tr -d '\\0' | tail -1")" = DONE ]; then
        [ -e "$D/runs/$n" ] || scp -rq -o BatchMode=yes "$HOST:$R/runs/$n" "$D/runs/"
        here=$(sha256sum "$D/runs/$n/model.pt" 2> /dev/null | cut -c1-64)
        there=$(remote "sha256sum $R/runs/$n/model.pt" | cut -c1-64)
        if [ -n "$here" ] && [ "$here" = "$there" ]; then back=$((back + 1)); else echo "CHECKSUM DIFFERS: $n"; fi
    else
        echo "not finished: $n"
    fi
    scp -q -o BatchMode=yes "$HOST:$R/logs/$n.log" "$D/logs/" 2> /dev/null
done
scp -q -o BatchMode=yes "$HOST:$R/logs/stage295_*.log" "$S/logs/" 2> /dev/null
for letter in "$@"; do for units in 8 10; do for tag in a b; do
    job=burden-s295-$letter-$units-$tag
    echo "== $job"; remote "runai training standard describe $job --project nglazman 2>&1" | grep -aiE 'evict|preempt|^Phase|not found' | cut -c1-220
done; done; done > $S/logs/events.txt 2>&1
echo "$(date '+%F %H:%M') copied: $back of $total runs (checksums equal); job starts $starts; events in $S/logs/events.txt"
if [ "$back" = "$total" ] && [ -f $S/score295.sh ]; then
    bash $S/score295.sh
else
    echo "not scoring: $([ "$back" = "$total" ] && echo "score295.sh is not written" || echo "runs are missing")"
fi

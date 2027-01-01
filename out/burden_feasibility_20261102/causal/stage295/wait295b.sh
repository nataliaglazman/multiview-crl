#!/bin/bash
# Stage 295 (rules in causal/stage295/NOTES.md): watches this stage's runs on both clusters, polling every 10 minutes
# (EVERY seconds). It replaces wait295.sh from 21 Dec 22:40, when the same runs were queued on CREATE as well (the
# user: "Queue on CREATE"). Run detached; the PID goes to wait.pid and the lines to wait.log.
#   bash causal/stage295/wait295b.sh a10 a20 a40
# From 22 Dec, for the one more dose (wait295b.sh a63), everything it counts is limited to the banks it is given: the
# jobs' logs, the listed jobs, the fresh logs and CREATE's queue. Its notes on the jobs go to logs/events_BANKS.txt and
# logs/create_jobs_BANKS.txt.
# Each poll reads, on each cluster, which runs' logs end in DONE and which hold a traceback (the run logs decide:
# Run:ai's list and describe misreport), prints the count of runs finished on either, Run:ai's job starts and listed
# states, and CREATE's queue. It then writes the runs finished on Run:ai to CREATE's stage295/done_elsewhere.txt, so
# a CREATE job that starts later does not train them again.
# It ends when every run is finished on one cluster or the other, on a traceback, after MAXH hours (default 60), or
# when all of this holds three polls in a row: both clusters answered, every Run:ai job has started at least once,
# no Run:ai run log changed for QUIET minutes (default 360), Run:ai lists no job of this stage running or waiting,
# and CREATE's queue holds no job of this stage.
# Then it copies each finished run back once (from Run:ai if it finished there, else from CREATE), compares
# model.pt's checksum with every cluster that finished it (a run finished on both must be the same file: the recipe
# is bit-identical between A100s), copies the run logs and the jobs' own logs (CREATE's as stage295_create_*.log,
# which gate G1 reads for the GPU's name), saves Run:ai's eviction events, names the jobs still queued, and, if
# every run is back, starts score295.sh. It deletes and cancels nothing.
# PROBE=1: one poll, nothing written. COPY=1: one poll, then the copy of what has finished so far, no scoring.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage295
CM=/run/user/$(id -u)/cm-create
RA=/nfs/home/nglazman/crl-2/multiview-crl/$D
RC=/scratch/users/k24058220/crl-2/multiview-crl/$D
[ $# -gt 0 ] || { echo "name the banks: a10 a20 a40"; exit 1; }
[ "${PROBE:-0}" = 1 ] || [ "${COPY:-0}" = 1 ] || echo $$ > $S/wait.pid
ra() { ssh -o BatchMode=yes -o ConnectTimeout=30 aicheadnode "$@"; }
cr() { ssh -o BatchMode=yes -o ConnectTimeout=30 -o ControlPath="$CM" create "$@"; }
names=()
for letter in "$@"; do for units in 8 10; do for s in 6 7 8 9 10 11 12 13 14 15; do
    names+=("ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_s295${letter}_abl_codebatch_predict1_c${units}_20k_a100_s$s")
done; done; done
total=${#names[@]}
banks=$(IFS='|'; echo "$*") tag_all=$(IFS=_; echo "$*")
jobs_n=$(( $# * 4 ))
QUIET=${QUIET:-360}
began=$(date +%s)
mkdir -p $S/logs
probe() {   # $1: ra or cr; $2: the logs folder there. Prints "DONE name", "TB name", then OK.
    "$1" "cd $2 2> /dev/null && for n in ${names[*]}; do
            [ -f \$n.log ] || continue
            [ \"\$(tail -c 300 \$n.log | tr -d '\\0' | tail -1)\" = DONE ] && echo \"DONE \$n\"
            grep -qa Traceback \$n.log && echo \"TB \$n\"
        done; echo OK" 2> /dev/null
}
count() { grep -c . <<< "$1" || true; }
idle=0 written=none
while true; do
    a=$(probe ra $RA/logs) c=$(probe cr $RC/logs)
    a_ok=$(grep -cx OK <<< "$a" || true) c_ok=$(grep -cx OK <<< "$c" || true)
    done_a=$(grep '^DONE ' <<< "$a" | cut -d' ' -f2 || true)
    done_c=$(grep '^DONE ' <<< "$c" | cut -d' ' -f2 || true)
    union=$(printf '%s\n%s\n' "$done_a" "$done_c" | grep . | sort -u || true)
    both=$(printf '%s\n%s\n' "$done_a" "$done_c" | grep . | sort | uniq -d || true)
    tb=$(grep -c '^TB ' <<< "$a$c" || true)
    read -r starts started <<< "$(ra "cd $RA/logs && echo \"\$(ls | grep -E '^stage295_($banks)_.*log' | xargs -r cat 2> /dev/null | grep -ac ' START ') \$(ls | grep -E '^stage295_($banks)_.*log' | xargs -r grep -al ' START ' 2> /dev/null | wc -l)\"" 2> /dev/null || echo '? ?')"
    list=$(ra "runai training standard list --project nglazman --page-size 300 2> /dev/null" | grep -aE "burden-s295-($banks)-" || true)
    states=$(awk '{print $4}' <<< "$list" | { grep . || true; } | sort | uniq -c | awk '{printf "%s %s, ", $1, $2}')
    live=$(grep -cE 'Running|Pending|Creating|Initializing' <<< "$list" || true)
    fresh=$(ra "find $RA/logs -name '*fixedpos_s295*' -mmin -$QUIET 2> /dev/null | grep -E 'fixedpos_s295($banks)_' | head -1")
    queue=$(cr "squeue -u \$USER -h -o '%j %T'" 2> /dev/null | grep -E "^s295-($banks)-" || true)
    queue_states=$(awk '{print $2}' <<< "$queue" | grep . | sort | uniq -c | awk '{printf "%s %s, ", $1, $2}')
    echo "$(date '+%F %H:%M') $(count "$union") of $total DONE (Run:ai $(count "$done_a"), CREATE $(count "$done_c"), both $(count "$both")); tracebacks $tb; Run:ai$([ "$a_ok" = 1 ] || echo ' NOT REACHED'): job starts ${starts:-?} (${started:-?} of $jobs_n jobs have started), listed: ${states:-none}; CREATE$([ "$c_ok" = 1 ] || echo ' NOT REACHED'): ${queue_states:-no job queued}"
    [ "${PROBE:-0}" = 1 ] && { echo "probe only: nothing written"; exit 0; }
    [ "${COPY:-0}" = 1 ] && break
    if [ "$a_ok" = 1 ] && [ "$c_ok" = 1 ] && [ "$done_a" != "$written" ]; then
        cr "cat > $RC/stage295/done_elsewhere.txt.part && mv $RC/stage295/done_elsewhere.txt.part $RC/stage295/done_elsewhere.txt" <<< "$done_a" \
            && written=$done_a
    fi
    [ "$(count "$union")" = "$total" ] && break
    [ "$tb" -gt 0 ] && { echo "a run raised a traceback"; break; }
    if [ "$a_ok" = 1 ] && [ "$c_ok" = 1 ] && [ "${started:-?}" != "?" ] && [ "$started" -ge "$jobs_n" ] && [ -z "$fresh" ] \
        && [ "${live:-0}" = 0 ] && [ -z "$queue" ]; then
        idle=$((idle + 1))
    else
        idle=0
    fi
    [ $idle -ge 3 ] && { echo "every Run:ai job started, no run log changed there for $QUIET minutes, none listed as live, CREATE's queue empty: runs are missing"; break; }
    [ $(( ($(date +%s) - began) / 3600 )) -ge "${MAXH:-60}" ] && { echo "stopped after ${MAXH:-60} hours"; break; }
    sleep "${EVERY:-600}"
done
back=0 twice=0
for n in "${names[@]}"; do
    in_a=$(grep -cx "$n" <<< "$done_a" || true) in_c=$(grep -cx "$n" <<< "$done_c" || true)
    if [ "$in_a" = 0 ] && [ "$in_c" = 0 ]; then echo "not finished: $n"; continue; fi
    if [ ! -e "$D/runs/$n" ]; then
        if [ "$in_a" = 1 ]; then scp -rq -o BatchMode=yes "aicheadnode:$RA/runs/$n" "$D/runs/"
        else scp -rq -o BatchMode=yes -o ControlPath="$CM" "create:$RC/runs/$n" "$D/runs/"; fi
    fi
    here=$(sha256sum "$D/runs/$n/model.pt" 2> /dev/null | cut -c1-64)
    ok=1
    [ -n "$here" ] || ok=0
    if [ "$in_a" = 1 ]; then
        [ "$here" = "$(ra "sha256sum $RA/runs/$n/model.pt" | cut -c1-64)" ] || { echo "CHECKSUM DIFFERS (Run:ai): $n"; ok=0; }
        scp -q -o BatchMode=yes "aicheadnode:$RA/logs/$n.log" "$D/logs/" 2> /dev/null
    fi
    if [ "$in_c" = 1 ]; then
        [ "$here" = "$(cr "sha256sum $RC/runs/$n/model.pt" | cut -c1-64)" ] || { echo "CHECKSUM DIFFERS (CREATE): $n"; ok=0; }
        if [ "$in_a" = 1 ]; then
            scp -q -o BatchMode=yes -o ControlPath="$CM" "create:$RC/logs/$n.log" "$S/logs/create_$n.log" 2> /dev/null
        else
            scp -q -o BatchMode=yes -o ControlPath="$CM" "create:$RC/logs/$n.log" "$D/logs/" 2> /dev/null
        fi
    fi
    [ $ok = 1 ] && back=$((back + 1))
    [ $ok = 1 ] && [ "$in_a" = 1 ] && [ "$in_c" = 1 ] && twice=$((twice + 1))
done
scp -q -o BatchMode=yes "aicheadnode:$RA/logs/stage295_*.log" "$S/logs/" 2> /dev/null
for f in $(cr "ls $RC/logs" 2> /dev/null | grep '^stage295_create_.*\.out$' || true); do
    scp -q -o BatchMode=yes -o ControlPath="$CM" "create:$RC/logs/$f" "$S/logs/${f%.out}.log" 2> /dev/null
done
for letter in "$@"; do for units in 8 10; do for tag in a b; do
    job=burden-s295-$letter-$units-$tag
    echo "== $job"; ra "runai training standard describe $job --project nglazman 2>&1" | grep -aiE 'evict|preempt|^Phase|not found' | cut -c1-220
done; done; done > $S/logs/events_$tag_all.txt 2>&1
cr "sacct -u \$USER -S 2026-12-21 -X --format=JobID%12,JobName%14,Submit%19,Start%19,Elapsed%10,State%12,NodeList%16 | grep -E 'JobID|s295'" > $S/logs/create_jobs_$tag_all.txt 2>&1
echo "$(date '+%F %H:%M') copied: $back of $total runs (checksums equal); finished on both clusters and identical: $twice; Run:ai job starts ${starts:-?}"
left_a=$(ra "runai training standard list --project nglazman --page-size 300 2> /dev/null" | grep -aE "burden-s295-($banks)-" | grep -E 'Running|Pending|Creating|Initializing' | awk '{print $1}' | tr '\n' ' ' || true)
left_c=$(cr "squeue -u \$USER -h -o '%j'" 2> /dev/null | grep -E "^s295-($banks)-" | tr '\n' ' ' || true)
echo "still queued or running, not needed any more if every run is back: Run:ai: ${left_a:-none}; CREATE: ${left_c:-none}"
[ "${COPY:-0}" = 1 ] && { echo "copy only: the runs finished so far are on the PC; not scoring"; exit 0; }
if [ "$back" = "$total" ] && [ -f $S/score295.sh ]; then
    bash $S/score295.sh
else
    echo "not scoring: runs are missing"
fi

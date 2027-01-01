#!/bin/bash
# Stage 355, the pilot, on its own (rules: NOTES.md). NOT started before the check has been reported and the pilot has its go.
#   GO=yes setsid nohup bash -c "$(cat auto355.sh)" > wait.log 2>&1 < /dev/null &          DRY=1 in front: the checks only
# It can be started again: a job with a mark in submitted/ is never submitted a second time. At most eight GPU runs, two at once, none while a job of stage 350, 352 or 353 is waiting.
# It stops at the first failed gate and touches no other stage's jobs.
set -uo pipefail
cd "${S355_HERE:-/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage355}" || exit 1
HOST=aicheadnode REPO=/nfs/home/nglazman/crl-2/multiview-crl D=out/burden_feasibility_20261102
R=$REPO/$D POLL=${S355_POLL:-120} LIMIT=8 ATONCE=2
remote() { if [ -n "${S355_REMOTE:-}" ]; then bash "$S355_REMOTE" "$@"; else ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@"; fi < /dev/null; }
send() { if [ -n "${S355_REMOTE:-}" ]; then bash "$S355_REMOTE" "$@"; else ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@"; fi; }
say() { echo "$(date '+%F %H:%M:%S') $*"; }
refuse() { say "STOPPED: $*"; exit 1; }
sha() { sha256sum "$1" | cut -c1-12; }
[ $# = 0 ] || refuse "no arguments are known (DRY=1 goes in front)"
grep -q '^MOCK 355 PASSES' mock355.log || refuse "the pilot has no passed trial"
for f in pilot355.py next355.py recount_pilot355.py job_train355.sh job_cpu355.sh spots355.py; do [ "$f" -ot mock355.log ] || refuse "$f is newer than its trial"; done
for f in pilot355.py next355.py spots355.py; do for j in job_train355.sh job_cpu355.sh; do grep -q "stage355/$f:$(sha $f)" $j || refuse "$j names another $f"; done; done
grep -q "stage355/recount_pilot355.py:$(sha recount_pilot355.py)" job_cpu355.sh || refuse "job_cpu355.sh names another recount_pilot355.py"
say "checks passed"
[ "${DRY:-0}" = 1 ] && exit 0
[ "${GO:-}" = yes ] || refuse "the pilot waits for its go (GO=yes in front)"
exec 9> watcher.lock; flock -n 9 || refuse "another watcher is running"
mkdir -p submitted out/logs
jobs_list() {  # the project's jobs, without colours; waits for as long as the login or the network fails
    local text
    while true; do
        text=$(remote "runai training standard list --project nglazman 2>&1" | sed 's/\x1b\[[0-9;]*m//g')
        if grep -q "Workload" <<< "$text" && ! grep -qiE 'authentication failed|token has expired|runai login' <<< "$text"; then echo "$text"; return; fi
        say "Run:ai does not answer (a login may be needed): $(tail -n 1 <<< "$text" | cut -c1-120)" >&2
        sleep $((POLL * 3))
    done
}
last_line() {  # LOG: the last line of a job's log; fails if the cluster does not answer
    remote "f=$R/adni/logs/stage355_$1.log; if [ -e \$f ]; then tail -n 1 \$f | tr -d '\\000' | cut -c1-230; fi; echo ANSWERED" | { t=$(cat); grep -q ANSWERED <<< "$t" && sed '/^ANSWERED$/d; s/ANSWERED$//' <<< "$t"; }
}
submit() {  # TAG gpu|cpu COMMAND: once only
    local name=burden-s355-${1//_/-} log=stage355_$1.log answer ask
    [ -e "submitted/$1" ] && return 0
    if awk '{print $1}' <<< "$(jobs_list)" | grep -qx "$name"; then say "$name exists already"; date '+%F %T' > "submitted/$1"; return 0; fi
    [ -z "$(last_line "$1")" ] || refuse "$name has a log but no mark"
    if [ "$2" = gpu ]; then
        [ "$(ls submitted | grep -cE '^(con|ae)_')" -lt $LIMIT ] || refuse "the eight GPU runs are used up"
        ask="--exclude-node dgxa100-a --exclude-node dgxa100-b --exclude-node dgxa100-c --exclude-node dgxa100-d --gpu-devices-request 1 --cpu-core-request 8 --cpu-core-limit 16 --cpu-memory-request 48G --cpu-memory-limit 96G --backoff-limit 50"
    else
        ask="--cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G --backoff-limit 20"
    fi
    date '+%F %T' > "submitted/$1"  # before the call: a call that breaks off half way is never repeated blindly
    answer=$(remote "runai training standard submit $name --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm --exclude-node h1 --exclude-node h2 --exclude-node h3 $ask \
        --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage355/$3 >> $D/adni/logs/$log 2>&1\" 2>&1") && { say "submitted $name"; return 0; }
    sleep "$POLL"
    awk '{print $1}' <<< "$(jobs_list)" | grep -qx "$name" && { say "submitted $name (the call broke off, the job exists)"; return 0; }
    rm -f "submitted/$1"
    refuse "$name was not accepted: $(tail -n 1 <<< "$answer" | cut -c1-200)"
}
others_wait() { grep -E '^ *burden-s35[023]' <<< "$(jobs_list)" | grep -vE 'Completed|Stopped' | grep -qE '[^0-9]0/([0-9]+|-)' && ! others_over; }
others_over() {  # Run:ai lists some finished jobs as Failed 0/-: is every such job's log at its end?
    local name log
    for name in $(grep -E '^ *burden-s35[023]' <<< "$(jobs_list)" | grep -vE 'Completed|Stopped' | grep -E '[^0-9]0/([0-9]+|-)' | awk '{print $1}'); do
        log=${name#burden-s}; log=${log//-/_}
        remote "tail -qn 1 $R/adni/logs/stage$log.log 2> /dev/null" | grep -qE ' (DONE|FAILED)' || return 1
    done
}
wait_done() {  # TAG: until that CPU job's log ends
    local now old=
    while true; do
        if now=$(last_line "$1"); then
            [ "$now" = "$old" ] || { say "$1: $now"; old=$now; }
            case "$now" in *"JOB FAILED"*) refuse "$1: $now" ;; *"JOB DONE $1"*) return 0 ;; esac
        fi
        sleep "$POLL"
    done
}
for f in pilot355.py next355.py spots355.py recount_pilot355.py job_train355.sh job_cpu355.sh; do
    [ "$(remote "sha256sum $R/stage355/$f 2> /dev/null" | cut -c1-12)" = "$(sha $f)" ] && continue
    [ -z "$(ls submitted)" ] || refuse "$f on the cluster is not the PC's, and jobs were already submitted"
    send "mkdir -p $R/stage355 $R/adni/logs && cat > $R/stage355/$f.new && mv $R/stage355/$f.new $R/stage355/$f" < "$f"
    [ "$(remote "sha256sum $R/stage355/$f" | cut -c1-12)" = "$(sha $f)" ] || refuse "$f was not copied whole"
done
say "the code is on the cluster"
submit banks cpu "job_cpu355.sh banks"
wait_done banks
old=
while true; do  # what the rules want trained, from the reads so far
    want=$(remote "cd $REPO && PYTHONDONTWRITEBYTECODE=1 python3 $D/stage355/next355.py $D/adni") || { sleep "$POLL"; continue; }
    [ -n "$want" ] || { sleep "$POLL"; continue; }
    [ "$want" = END ] && break
    open=0 now=
    for tag in $(ls submitted | grep -E '^(con|ae)_'); do
        if status=$(last_line "$tag"); then
            now="$now $tag: ${status:-no log yet};"
            case "$status" in *"JOB FAILED"*) refuse "$tag: $status" ;; *"JOB DONE"*) continue ;; esac
        fi
        open=$((open + 1))
    done
    [ "$now" = "$old" ] || { say "wanted: $(tr '\n' ' ' <<< "$want");$now"; old=$now; }
    for tag in $want; do
        [ -e "submitted/$tag" ] && continue
        [ $open -lt $ATONCE ] || break
        case "$tag" in ae_*) [ -n "$(remote "cat $R/adni/stage353/CHOICE 2> /dev/null")" ] || continue ;; esac
        if others_wait; then say "a job of stage 350, 352 or 353 waits: nothing is submitted"; break; fi
        submit "$tag" gpu "job_train355.sh $tag"
        open=$((open + 1))
    done
    sleep "$POLL"
done
say "ALL RUNS READ"
submit score cpu "job_cpu355.sh score"
wait_done score
for f in $(remote "cd $R/adni && ls stage355/pilot.json stage355/pilot.txt stage355/logs/*.log stage355/curves/*.json logs/stage355_*.log"); do
    n=$(remote "grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/adni/$f")
    case "$f" in *.log) to=out/logs/ ;; *) to=out/ ;; esac
    if [ "$n" = 0 ]; then remote "cat $R/adni/$f" > "$to$(basename "$f")"; else say "not copied (looks like a subject ID on $n lines): $f"; fi
done
cat out/pilot.txt out/logs/recount_pilot.log
say "PILOT DONE"

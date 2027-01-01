#!/bin/bash
# Stage 364 on its own (rules: NOTES.md; stage 355's watcher, adapted). Covered by the owner's choice of 27 Dec 2026, 07:43 GMT: twelve GPU runs and the CPU job that reads them.
#   GO=yes setsid nohup bash -c "$(cat auto364.sh)" > wait.log 2>&1 < /dev/null &          DRY=1 in front: the checks only
# It can be started again: a job with a mark in submitted/ is never submitted a second time. At most twelve GPU runs, two at once, none while a job of stage 350, 352 or 353 is waiting.
# It stops at the first failed gate and touches no other stage's jobs. No read is made, shown or copied before the twelfth run is done.
set -uo pipefail
cd "${S364_HERE:-/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage364}" || exit 1
HOST=aicheadnode REPO=/nfs/home/nglazman/crl-2/multiview-crl D=out/burden_feasibility_20261102
R=$REPO/$D POLL=${S364_POLL:-120} LIMIT=12 ATONCE=2
ORDER=$(for s in 1 2 3; do echo con_32_s$s ae_32_s$s con_32x4_s$s ae_32x4_s$s; done)
remote() { if [ -n "${S364_REMOTE:-}" ]; then bash "$S364_REMOTE" "$@"; else ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@"; fi < /dev/null; }
send() { if [ -n "${S364_REMOTE:-}" ]; then bash "$S364_REMOTE" "$@"; else ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@"; fi; }
say() { echo "$(date '+%F %H:%M:%S') $*"; }
refuse() { say "STOPPED: $*"; exit 1; }
sha() { sha256sum "$1" | cut -c1-12; }
[ $# = 0 ] || refuse "no arguments are known (DRY=1 goes in front)"
CODE="score364.py recount364.py job_train364.sh job_score364.sh banks.sha256"
grep -q '^MOCK 364 PASSES' mock364.log || refuse "no passed trial"
for f in $CODE; do [ "$f" -ot mock364.log ] || refuse "$f is newer than its trial"; done
grep -q "stage364/banks.sha256:$(sha banks.sha256)" job_train364.sh || refuse "job_train364.sh names other scans"
for j in job_train364.sh job_score364.sh; do grep -q "stage364/score364.py:$(sha score364.py)" $j || refuse "$j names another score364.py"; done
grep -q "stage364/recount364.py:$(sha recount364.py)" job_score364.sh || refuse "job_score364.sh names another recount364.py"
say "checks passed"
[ "${DRY:-0}" = 1 ] && exit 0
[ "${GO:-}" = yes ] || refuse "it waits for its go (GO=yes in front)"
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
    remote "f=$R/adni/logs/stage364_$1.log; if [ -e \$f ]; then tail -n 1 \$f | tr -d '\\000' | cut -c1-230; fi; echo ANSWERED" | { t=$(cat); grep -q ANSWERED <<< "$t" && sed '/^ANSWERED$/d; s/ANSWERED$//' <<< "$t"; }
}
submit() {  # TAG gpu|cpu COMMAND: once only
    local name=burden-s364-${1//_/-} log=stage364_$1.log answer ask
    [ -e "submitted/$1" ] && return 0
    if awk '{print $1}' <<< "$(jobs_list)" | grep -qx "$name"; then say "$name exists already"; date '+%F %T' > "submitted/$1"; return 0; fi
    [ -z "$(last_line "$1")" ] || refuse "$name has a log but no mark"
    if [ "$2" = gpu ]; then
        [ "$(ls submitted | grep -cE '^(con|ae)_')" -lt $LIMIT ] || refuse "the twelve GPU runs are used up"
        ask="--exclude-node dgxa100-a --exclude-node dgxa100-b --exclude-node dgxa100-c --exclude-node dgxa100-d --gpu-devices-request 1 --cpu-core-request 8 --cpu-core-limit 16 --cpu-memory-request 48G --cpu-memory-limit 96G --backoff-limit 50"
    else
        ask="--cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G --backoff-limit 20"
    fi
    date '+%F %T' > "submitted/$1"  # before the call: a call that breaks off half way is never repeated blindly
    answer=$(remote "runai training standard submit $name --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm --exclude-node h1 --exclude-node h2 --exclude-node h3 $ask \
        --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage364/$3 >> $D/adni/logs/$log 2>&1\" 2>&1") && { say "submitted $name"; return 0; }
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
for f in $CODE; do
    [ "$(remote "sha256sum $R/stage364/$f 2> /dev/null" | cut -c1-12)" = "$(sha $f)" ] && continue
    [ -z "$(ls submitted)" ] || refuse "$f on the cluster is not the PC's, and jobs were already submitted"
    send "mkdir -p $R/stage364 $R/adni/logs && cat > $R/stage364/$f.new && mv $R/stage364/$f.new $R/stage364/$f" < "$f"
    [ "$(remote "sha256sum $R/stage364/$f" | cut -c1-12)" = "$(sha $f)" ] || refuse "$f was not copied whole"
done
say "the code is on the cluster"
old=
while true; do
    open=0 now=
    for tag in $(ls submitted | grep -E '^(con|ae)_'); do
        if status=$(last_line "$tag"); then
            now="$now $tag: ${status:-no log yet};"
            case "$status" in *"JOB FAILED"*) refuse "$tag: $status" ;; *"JOB DONE"*) continue ;; esac
        fi
        open=$((open + 1))
    done
    [ "$now" = "$old" ] || { say "$now"; old=$now; }
    [ "$(ls submitted | grep -cE '^(con|ae)_')" = $LIMIT ] && [ $open = 0 ] && break
    for tag in $ORDER; do
        [ -e "submitted/$tag" ] && continue
        [ $open -lt $ATONCE ] || break
        if others_wait; then say "a job of stage 350, 352 or 353 waits: nothing is submitted"; break; fi
        submit "$tag" gpu "job_train364.sh $tag"
        open=$((open + 1))
    done
    sleep "$POLL"
done
say "ALL TWELVE RUNS ARE DONE"
submit score cpu job_score364.sh
wait_done score
for f in $(remote "cd $R/adni && ls stage364/result.json stage364/result.txt stage364/logs/*.log stage364/curves/*.json logs/stage364_*.log"); do
    n=$(remote "grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/adni/$f")
    case "$f" in *.log) to=out/logs/ ;; *) to=out/ ;; esac
    if [ "$n" = 0 ]; then remote "cat $R/adni/$f" > "$to$(basename "$f")"; else say "not copied (looks like a subject ID on $n lines): $f"; fi
done
cat out/result.txt out/logs/recount.log
say "STAGE DONE"

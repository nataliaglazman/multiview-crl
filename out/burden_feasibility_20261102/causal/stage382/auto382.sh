#!/bin/bash
# Stage 382 on its own (rules: NOTES.md; stage 364's watcher, adapted). Covered by Natalia's choice of 27 Dec 2026, 23:06 GMT: three GPU runs and the CPU jobs that read them.
#   GO=yes setsid nohup bash -c "$(cat auto382.sh)" > wait.log 2>&1 < /dev/null &          DRY=1 in front: the checks only
# It can be started again: a job with a mark in submitted/ is never submitted a second time. At most three GPU runs, two at once. It stops at the first failed gate and touches no other stage's jobs.
set -uo pipefail
cd "${S382_HERE:-/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage382}" || exit 1
HOST=aicheadnode REPO=/nfs/home/nglazman/crl-2/multiview-crl D=out/burden_feasibility_20261102
R=$REPO/$D POLL=${S382_POLL:-90} LIMIT=3 ATONCE=2
ORDER="swap_32_s1 swap_32_s2 swap_32_s3"
remote() { if [ -n "${S382_REMOTE:-}" ]; then bash "$S382_REMOTE" "$@"; else ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@"; fi < /dev/null; }
send() { if [ -n "${S382_REMOTE:-}" ]; then bash "$S382_REMOTE" "$@"; else ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@"; fi; }
say() { echo "$(date '+%F %H:%M:%S') $*"; }
refuse() { say "STOPPED: $*"; exit 1; }
sha() { sha256sum "$1" | cut -c1-12; }
[ $# = 0 ] || refuse "no arguments are known (DRY=1 goes in front)"
CODE="warm.py whole382.py cubes382.py match382.py score382.py bias382.py recount382.py job_train382.sh job_score382.sh"
grep -q '^MOCK 382 PASSES' mock382.log || refuse "no passed trial"
for f in $CODE; do [ "$f" -ot mock382.log ] || refuse "$f is newer than its trial"; done
[ "$(tail -n 1 check_copy382.log)" = "CHECK COPY 382 PASSES $(sha warm.py)" ] || refuse "gate 3 has not passed for this trainer"
for f in warm.py whole382.py cubes382.py match382.py score382.py; do grep -q "stage382/$f:$(sha $f)" job_train382.sh || refuse "job_train382.sh names another $f"; done
for f in score382.py bias382.py recount382.py; do grep -q "stage382/$f:$(sha $f)" job_score382.sh || refuse "job_score382.sh names another $f"; done
[ "$(sha rules_frozen.md)" = b79ef1d5a247 ] || refuse "the frozen rules changed"
say "checks passed (gate 3: $(tail -n 1 check_copy382.log))"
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
last_line() {  # TAG: the last line of a job's log; fails if the cluster does not answer
    remote "f=$R/adni/logs/stage382_$1.log; if [ -e \$f ]; then tail -n 1 \$f | tr -d '\\000' | cut -c1-230; fi; echo ANSWERED" | { t=$(cat); grep -q ANSWERED <<< "$t" && sed '/^ANSWERED$/d; s/ANSWERED$//' <<< "$t"; }
}
submit() {  # TAG gpu|cpu COMMAND: once only
    local name=burden-s382-${1//_/-} log=stage382_$1.log answer ask
    [ -e "submitted/$1" ] && return 0
    if awk '{print $1}' <<< "$(jobs_list)" | grep -qx "$name"; then say "$name exists already"; date '+%F %T' > "submitted/$1"; return 0; fi
    [ -z "$(last_line "$1")" ] || refuse "$name has a log but no mark"
    if [ "$2" = gpu ]; then
        [ "$(ls submitted | grep -c '^swap_')" -lt $LIMIT ] || refuse "the three GPU runs are used up"
        ask="--exclude-node dgxa100-a --exclude-node dgxa100-b --exclude-node dgxa100-c --exclude-node dgxa100-d --gpu-devices-request 1 --cpu-core-request 8 --cpu-core-limit 16 --cpu-memory-request 48G --cpu-memory-limit 96G --backoff-limit 50"
    else
        ask="--cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G --backoff-limit 50"
    fi
    date '+%F %T' > "submitted/$1"  # before the call: a call that breaks off half way is never repeated blindly
    answer=$(remote "runai training standard submit $name --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm --exclude-node h1 --exclude-node h2 --exclude-node h3 $ask \
        --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage382/$3 >> $D/adni/logs/$log 2>&1\" 2>&1") && { say "submitted $name"; return 0; }
    sleep "$POLL"
    awk '{print $1}' <<< "$(jobs_list)" | grep -qx "$name" && { say "submitted $name (the call broke off, the job exists)"; return 0; }
    mv "submitted/$1" "not_accepted_$1"
    refuse "$name was not accepted: $(tail -n 1 <<< "$answer" | cut -c1-200)"
}
for f in $CODE; do
    [ "$(remote "sha256sum $R/stage382/$f 2> /dev/null" | cut -c1-12)" = "$(sha $f)" ] && continue
    [ -z "$(ls submitted)" ] || refuse "$f on the cluster is not the PC's, and jobs were already submitted"
    send "mkdir -p $R/stage382 $R/adni/logs && cat > $R/stage382/$f.new && mv $R/stage382/$f.new $R/stage382/$f" < "$f"
    [ "$(remote "sha256sum $R/stage382/$f" | cut -c1-12)" = "$(sha $f)" ] || refuse "$f was not copied whole"
done
say "the code is on the cluster"
old=
while true; do
    open=0 now= left=0 early=
    for tag in $ORDER early late; do
        [ -e "submitted/$tag" ] || { left=$((left + 1)); continue; }
        ended=
        if status=$(last_line "$tag"); then
            now="$now $tag: ${status:-no log yet};"
            case "$status" in *"JOB FAILED"*) refuse "$tag: $status" ;; *"JOB DONE"*) ended=yes ;; esac
        fi
        case $tag in swap_*) [ -n "$ended" ] || open=$((open + 1)) ;; early) early=$ended ;; late) [ -n "$ended" ] && { say "$now"; break 2; } ;; esac
    done
    [ "$now" = "$old" ] || { say "$now"; old=$now; }
    for tag in $ORDER; do
        [ -e "submitted/$tag" ] && continue
        [ $open -lt $ATONCE ] || break
        submit "$tag" gpu "job_train382.sh $tag"
        open=$((open + 1))
    done
    submit early cpu "job_score382.sh early"
    [ "$(ls submitted | grep -c '^swap_')" = $LIMIT ] && [ $open = 0 ] && [ "$early" = yes ] && { [ -e submitted/late ] || say "ALL THREE RUNS ARE DONE"; submit late cpu "job_score382.sh late"; }
    sleep "$POLL"
done
for f in $(remote "cd $R/adni && ls stage382/amount.* stage382/bias.* stage382/logs/*.log stage382/curves/*.json stage382/match/*.json logs/stage382_*.log"); do
    n=$(remote "grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/adni/$f")
    case "$f" in *.log) to=out/logs/ ;; */curves/* | */match/*) to=out/$(basename "$(dirname "$f")")/ ;; *) to=out/ ;; esac
    mkdir -p "$to"
    if [ "$n" = 0 ]; then remote "cat $R/adni/$f" > "$to$(basename "$f")"; else say "not copied (looks like a subject ID on $n lines): $f"; fi
done
cat out/amount.txt out/bias.txt out/logs/recount.log
say "STAGE DONE"

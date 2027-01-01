#!/bin/bash
# Stage 353, everything after the tests (rules: NOTES.md): copies the checked code to the cluster, makes the tuning scans, submits the three tuning runs, chooses the set-up, submits the
# three final runs, scores them and copies the group results back. Covered by the user's choice of 26 December 2026, 18:03 GMT (NOTES.md). Runs on the PC on its own:
#   setsid nohup bash -c "$(cat auto353.sh)" > wait.log 2>&1 < /dev/null &          DRY=1 in front: the checks only
# It can be started again: a job with a mark in submitted/ is never submitted a second time. At most six GPU runs. It stops at the first failed gate, and touches no other stage's jobs.
set -uo pipefail
cd "${S353_HERE:-/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage353}" || exit 1
HOST=aicheadnode REPO=/nfs/home/nglazman/crl-2/multiview-crl D=out/burden_feasibility_20261102
R=$REPO/$D POLL=${S353_POLL:-120} LIMIT=6
remote() { if [ -n "${S353_REMOTE:-}" ]; then bash "$S353_REMOTE" "$@"; else ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@"; fi < /dev/null; }
send() { if [ -n "${S353_REMOTE:-}" ]; then bash "$S353_REMOTE" "$@"; else ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@"; fi; }
say() { echo "$(date '+%F %H:%M:%S') $*"; }
refuse() { say "STOPPED: $*"; exit 1; }
sha() { sha256sum "$1" | cut -c1-12; }

# --- checks
[ $# = 0 ] || refuse "no arguments are known (DRY=1 goes in front)"
grep -q '^CHECK COPY 353 PASSES' check_copy353.log && [ warm.py -ot check_copy353.log ] || refuse "the trainer copy has no passed check"
grep -q '^MOCK 353 PASSES' mock353.log || refuse "the jobs have no passed rehearsal"
grep -q '^TRIAL DONE' trial353.log || refuse "the scoring code has no passed trial"
for f in tune353.py whole353.py warm.py job_train353.sh job_cpu353.sh; do [ "$f" -ot mock353.log ] || refuse "$f is newer than its rehearsal"; done
for f in fair353.py recount353.py; do [ "$f" -ot trial353.log ] || refuse "$f is newer than its trial"; grep -q "^check .D/stage353/$f $(sha $f)$" job_score353.sh || refuse "the scoring job names another $f"; done
for f in tune353.py whole353.py warm.py; do grep -q "stage353/$f:$(sha $f)" job_train353.sh || refuse "the training job names another $f"; done
grep -q "stage353/tune353.py:$(sha tune353.py)" job_cpu353.sh || refuse "the CPU job names another tune353.py"
grep -q "TRAINER_SHA = \"$(sha warm.py)\"" whole353.py || refuse "whole353.py names another trainer"
for f in job_*.sh; do bash -n "$f" || refuse "$f does not parse"; done
say "checks passed"
[ "${DRY:-0}" = 1 ] && exit 0
exec 9> watcher.lock; flock -n 9 || refuse "another watcher is running"
mkdir -p submitted out/logs

# --- helpers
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
    remote "f=$R/adni/logs/$1; if [ -e \$f ]; then tail -n 1 \$f | tr -d '\\000' | cut -c1-230; fi; echo ANSWERED" | { t=$(cat); grep -q ANSWERED <<< "$t" && sed '/^ANSWERED$/d; s/ANSWERED$//' <<< "$t"; }
}
submit() {  # NAME LOG gpu|cpu COMMAND: once only
    local name=$1 log=$2 kind=$3 command=$4 ask list answer
    [ -e "submitted/$name" ] && return 0
    list=$(jobs_list)
    if awk '{print $1}' <<< "$list" | grep -qx "$name"; then say "$name exists already"; date '+%F %T' > "submitted/$name"; return 0; fi
    [ -z "$(last_line "$log")" ] || refuse "$name has a log but no mark"
    if [ "$kind" = gpu ]; then
        [ "$(ls submitted | grep -cE -- '-(tune|final)-')" -lt $LIMIT ] || refuse "the six GPU runs are used up"
        ask="--exclude-node dgxa100-a --exclude-node dgxa100-b --exclude-node dgxa100-c --exclude-node dgxa100-d --gpu-devices-request 1 --cpu-core-request 8 --cpu-core-limit 16 --cpu-memory-request 48G --cpu-memory-limit 96G --backoff-limit 50"
    else
        ask="--cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G --backoff-limit 20"
    fi
    date '+%F %T' > "submitted/$name"  # before the call: a call that breaks off half way is never repeated blindly
    answer=$(remote "runai training standard submit $name --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm --exclude-node h1 --exclude-node h2 --exclude-node h3 $ask \
        --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage353/$command >> $D/adni/logs/$log 2>&1\" 2>&1") && { say "submitted $name"; return 0; }
    sleep "$POLL"
    awk '{print $1}' <<< "$(jobs_list)" | grep -qx "$name" && { say "submitted $name (the call broke off, the job exists)"; return 0; }
    rm -f "submitted/$name"
    refuse "$name was not accepted: $(tail -n 1 <<< "$answer" | cut -c1-200)"
}
others_wait() {  # does stage 350 or 352 have a job that is not running and not over?
    grep -E '^ *burden-s35[02]' <<< "$(jobs_list)" | grep -vE 'Completed|Stopped' | grep -qE '[^0-9]0/([0-9]+|-)'  # Run:ai at times lists a waiting job as Failed with 0/-
}
wait_done() {  # LOG WORDS_DONE WORDS_FAILED: until that job's log ends so
    local now old=
    while true; do
        if now=$(last_line "$1"); then
            if [ "$now" != "$old" ]; then say "$1: $now"; old=$now; fi
            case "$now" in *"$3"*) refuse "$1: $now" ;; *"$2"*) return 0 ;; esac
        fi
        sleep "$POLL"
    done
}
gpu_round() {  # "NAME|LOG|COMMAND" ...: submits them as places allow and waits for all
    local row name log command open now old= left=("$@") status room
    while true; do
        open=0 now=
        for row in "$@"; do
            IFS='|' read -r name log command <<< "$row"
            if [ -e "submitted/$name" ]; then
                if status=$(last_line "$log"); then
                    now="$now ${name#burden-s353-}: ${status:-no log yet};"
                    case "$status" in *"JOB FAILED"*) refuse "$name: $status" ;; *"JOB DONE"*) continue ;; esac
                fi
                open=$((open + 1))
            fi
        done
        if [ "$now" != "$old" ]; then say "$now"; old=$now; fi
        left=(); for row in "$@"; do [ -e "submitted/${row%%|*}" ] || left+=("$row"); done
        [ ${#left[@]} = 0 ] && [ $open = 0 ] && return 0
        if [ ${#left[@]} -gt 0 ]; then
            room=3; others_wait && room=2
            if [ $open -lt $room ]; then IFS='|' read -r name log command <<< "${left[0]}"; submit "$name" "$log" gpu "$command"; continue; fi
        fi
        sleep "$POLL"
    done
}

# --- the code
for f in tune353.py whole353.py warm.py fair353.py recount353.py job_train353.sh job_cpu353.sh job_score353.sh; do
    have=$(remote "sha256sum $R/stage353/$f 2> /dev/null" | cut -c1-12)
    [ "$have" = "$(sha $f)" ] && continue
    [ -z "$(ls submitted)" ] || refuse "$f on the cluster is not the PC's, and jobs were already submitted"
    send "mkdir -p $R/stage353 $R/adni/logs && cat > $R/stage353/$f" < "$f"
    [ "$(remote "sha256sum $R/stage353/$f" | cut -c1-12)" = "$(sha $f)" ] || refuse "$f was not copied whole"
done
say "the code is on the cluster"

# --- round 1
submit burden-s353-prep stage353_prep.log cpu "job_cpu353.sh prep"
wait_done stage353_prep.log "CPU JOB DONE prep" "CPU JOB FAILED"
gpu_round "burden-s353-tune-a|stage353_tune_a.log|job_train353.sh tune A 42" "burden-s353-tune-b|stage353_tune_b.log|job_train353.sh tune B 42" "burden-s353-tune-c|stage353_tune_c.log|job_train353.sh tune C 42"
say "ROUND 1 TRAINED"
submit burden-s353-choose stage353_choose.log cpu "job_cpu353.sh choose"
wait_done stage353_choose.log "CPU JOB DONE choose" "CPU JOB FAILED"
until arm=$(remote "cat $R/adni/stage353/CHOICE") && [ -n "$arm" ]; do sleep "$POLL"; done
case "$arm" in A | B | C) ;; *) refuse "no such choice: $arm" ;; esac
say "CHOSEN $arm; $(remote "grep '^SCORE' $R/adni/logs/stage353_choose.log" | tr '\n' ' ')"

# --- round 2
gpu_round "burden-s353-final-s42|stage353_final_s42.log|job_train353.sh final $arm 42" "burden-s353-final-s1|stage353_final_s1.log|job_train353.sh final $arm 1" "burden-s353-final-s2|stage353_final_s2.log|job_train353.sh final $arm 2"
say "ROUND 2 TRAINED"

# --- scoring
submit burden-s353-score stage353_score.log cpu "job_score353.sh"
wait_done stage353_score.log "TUNED PAIR DONE" "TUNED PAIR FAILED"
for f in $(remote "cd $R/adni && ls stage353/choice.json stage353/CHOICE stage353/result.json stage353/rule.txt stage353/logs/join.log stage353/logs/recount.log stage353/logs/prep.log stage353/logs/choose.log stage353/curves/*.json logs/stage353_*.log logs/adni_n4_96_*_j1p5_aerecon_scanonly_s*.log | grep -E 's353|stage353|_40k_'"); do
    n=$(remote "grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/adni/$f")
    case "$f" in *.log) to=out/logs/ ;; *) to=out/ ;; esac
    if [ "$n" = 0 ]; then remote "cat $R/adni/$f" > "$to$(basename "$f")"; else say "not copied (looks like a subject ID on $n lines): $f"; fi
done
say "copied back"
cat out/rule.txt out/logs/recount.log
say "STAGE 353 DONE"

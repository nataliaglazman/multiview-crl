#!/bin/bash
# Stage 345, everything on the cluster, in order (the user's OK: 26 December 2026, 12:07 GMT, NOTES.md): copies the checked code; ONE CPU job draws the spots; FIVE V100 jobs
# train the 20 networks, one job per seed; ONE CPU job scores them. Then it copies the group results back (each checked for subject IDs) and shows the rules.
# It can be started again: nothing is submitted twice, and a part that is done is not repeated.
#   setsid nohup bash -c "$(cat run345.sh)" > wait.log 2>&1 < /dev/null &          DRY=1: the checks only
#   PART=train: only the spots and the training are checked and submitted; started again without it, the script waits for them and scores
set -uo pipefail
cd /home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage345 || exit 1
HOST=aicheadnode REPO=/nfs/home/nglazman/crl-2/multiview-crl D=out/burden_feasibility_20261102
R=$REPO/$D POLL=${S345_POLL:-60} PART=${PART:-all} CODE="spots345.py job_plant345.sh job_train345.sh"
remote() {  # five tries when ssh itself fails (255)
    local k status
    for k in 1 2 3 4 5; do
        ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@"
        status=$?
        [ $status = 255 ] || return $status
        sleep "${S345_WAIT:-20}"
    done
    return 255
}
say() { echo "$(date '+%F %H:%M:%S') $*"; }
refuse() { say "REFUSED: $*"; exit 1; }
sha() { sha256sum "$1" | cut -c1-12; }
grep -qx 'MOCK 345 PASSES' mock345.log || refuse "the training has no passed trial"
for f in $CODE; do [ "$f" -ot mock345.log ] || refuse "$f is newer than its trial"; done
for f in job_plant345.sh job_train345.sh; do grep -qE "spots345.py[ :]$(sha spots345.py)" $f || refuse "$f names another spots345.py"; done
jobs=$(remote "runai training standard list --project nglazman 2>&1" < /dev/null) || refuse "runai: $(tail -n 1 <<< "$jobs")"
grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs" && refuse "runai is not logged in"
if [ "$PART" = all ]; then
    grep -qx 'TRIAL DONE' trial345.log && grep -qx 'MOCK 345 PASSES' mock345_score.log || refuse "the scoring has no passed trial"
    for f in score345.py recount345.py job_score345.sh; do [ "$f" -ot mock345_score.log ] || refuse "$f is newer than its trial"; done
    for f in score345.py recount345.py; do
        [ "$f" -ot trial345.log ] || refuse "$f is newer than its trial"
        grep -qx "check $D/stage345/$f $(sha $f)" job_score345.sh || refuse "job_score345.sh names another $f"
    done
    want=$(grep -E '^check ' job_score345.sh | grep -v /stage345/)
    other=$(remote "cd $REPO && while read -r _ f s; do [ \"\$(sha256sum \"\$f\" 2> /dev/null | cut -c1-12)\" = \"\$s\" ] && echo same || echo \"\$f\"; done" <<< "$want")
    [ "$(grep -cx same <<< "$other")" = "$(wc -l <<< "$want")" ] || refuse "other files on the cluster than here: $(grep -vx same <<< "$other" | tr '\n' ' ')"
    say "$(wc -l <<< "$want") files of the scoring are the checked ones on the cluster"
    CODE="$CODE score345.py recount345.py job_score345.sh"
fi
say "checks passed ($PART)"
[ "${DRY:-0}" = 1 ] && exit 0
for f in $CODE; do  # a file that is there already is left alone: a running job may be reading it
    [ "$(remote "sha256sum $R/stage345/$f 2> /dev/null" < /dev/null | cut -c1-12)" = "$(sha $f)" ] && continue
    remote "mkdir -p $R/stage345 $R/adni/logs && cat > $R/stage345/$f.new && mv $R/stage345/$f.new $R/stage345/$f" < "$f"
    [ "$(remote "sha256sum $R/stage345/$f" < /dev/null | cut -c1-12)" = "$(sha $f)" ] || refuse "$f was not copied whole"
done

last() { remote "tail -n 1 $R/adni/logs/stage345_$1.log 2> /dev/null | cut -c1-250" < /dev/null; }  # LOG
submit() {  # NAME, LOG, SCRIPT AND ITS ARGUMENTS, RESOURCES...: once. Run:ai's list can leave out running jobs, so each name is noted in submitted.txt
    local name=$1 log=$2 what=$3 said; shift 3
    grep -qx "$name" submitted.txt 2> /dev/null && { say "$name was submitted before"; return; }
    if [ -n "$(last "$log")" ]; then
        say "$name has a log already"
    elif said=$(remote "runai training standard submit $name --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $* \
        --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage345/$what >> $D/adni/logs/stage345_$log.log 2>&1\" 2>&1" < /dev/null); then
        say "submitted $name"
    else
        grep -qi 'already exists' <<< "$said" || refuse "$name was not accepted: $(tail -n 2 <<< "$said" | tr '\n' ' ')"
        say "$name exists already"
    fi
    echo "$name" >> submitted.txt
}
NOT_H="--exclude-node h1 --exclude-node h2 --exclude-node h3"
CPU="$NOT_H --backoff-limit 20 --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G"
GPU="$NOT_H --exclude-node dgxa100-a --exclude-node dgxa100-b --exclude-node dgxa100-c --exclude-node dgxa100-d --backoff-limit 50 --gpu-devices-request 1
    --cpu-core-request 8 --cpu-core-limit 16 --cpu-memory-request 48G --cpu-memory-limit 96G"
wait_for() {  # LOG...: until each log ends with JOB DONE; prints a line when something changed
    local old= now l bad
    while true; do
        now=$(remote "cd $R/adni; for l in $*; do echo \"\$l: \$(tail -n 1 logs/stage345_\$l.log 2> /dev/null | cut -c12-220);\"; done
            for f in logs/adni_n4_192_*_g02_spots4_*.log; do [ -e \"\$f\" ] && grep -aE '^step +[0-9]+ global' \"\$f\" | tail -n 1 | awk '{print int(\$2 / 2000) * 2}'; done | sort -n | uniq -c | awk '{printf \"%s at %sk  \", \$1, \$2}'
            echo; echo \"parts \$(ls stage345/parts 2> /dev/null | grep -vc tmp) of 24\"" < /dev/null) || { sleep "$POLL"; continue; }
        [ "$now" = "$old" ] || { say "$(tr '\n' ' ' <<< "$now")"; old=$now; }
        bad=$(grep 'JOB FAILED' <<< "$now") && { say "stopped: $bad"; exit 1; }
        [ "$(grep -c 'JOB DONE' <<< "$now")" = $# ] && return
        sleep "$POLL"
    done
}
flat() { tr -s '\n ' ' ' <<< "$1"; }
case "$(last plant)" in *"JOB DONE"*) ;; *) submit burden-s345-plant plant job_plant345.sh $(flat "$CPU") ;; esac
wait_for plant
for s in 42 1 2 3 4; do case "$(last "s$s")" in *"JOB DONE"*) ;; *) submit "burden-s345-s$s" "s$s" "job_train345.sh $s" $(flat "$GPU") ;; esac; done
[ "$PART" = all ] || { say "the training is submitted"; exit 0; }
wait_for s42 s1 s2 s3 s4
case "$(last score)" in *"JOB DONE"*) ;; *) submit burden-s345-score score job_score345.sh $(flat "$CPU") ;; esac
wait_for score
mkdir -p out/logs out/curves
for f in $(remote "cd $R/adni && ls stage345/result.json stage345/rule.txt stage345/plant.json stage345/logs/plant.log stage345/logs/recount.log stage345/curves/*.json logs/stage345_*.log" < /dev/null); do
    n=$(remote "grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/adni/$f" < /dev/null)
    case "$f" in *.log) to=out/logs/ ;; */curves/*) to=out/curves/ ;; *) to=out/ ;; esac
    if [ "$n" = 0 ]; then scp -q -o BatchMode=yes "$HOST:$R/adni/$f" "$to"; else say "not copied (looks like a subject ID on $n lines): $f"; fi
done
say "SPOTS AND NETWORKS DONE, copied back"
cat out/rule.txt out/logs/recount.log

#!/bin/bash
# Stage 349: one CPU job on the cluster, only after the user's yes (NOTES.md). Copies the three files, submits the job once, waits, copies the group results back.
#   setsid nohup bash -c "$(cat run349.sh)" > wait.log 2>&1 < /dev/null &          DRY=1: the checks only
set -uo pipefail
cd /home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage349 || exit 1
HOST=aicheadnode REPO=/nfs/home/nglazman/crl-2/multiview-crl D=out/burden_feasibility_20261102
R=$REPO/$D LOG=adni/logs/stage349_tiny.log old=
remote() {  # five tries when ssh itself fails (255)
    local k status
    for k in 1 2 3 4 5; do
        ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@"
        status=$?
        [ $status = 255 ] || return $status
        sleep 20
    done
    return 255
}
say() { echo "$(date '+%F %H:%M:%S') $*"; }
refuse() { say "REFUSED: $*"; exit 1; }
sha() { sha256sum "$1" | cut -c1-12; }
grep -qx 'TRIAL DONE' trial349.log || refuse "no passed trial"
# RESTART_LATER=1: the first mock ran the whole job from start to end (mock349_first.log); only the restart of a killed job is still being tried (mock349.log)
if ! grep -qx 'MOCK 349 PASSES' mock349.log; then
    [ "${RESTART_LATER:-0}" = 1 ] && grep -q 'JOB DONE tiny' mock349_first.log || refuse "no passed mock"
    for f in tiny349.py recount349.py job_tiny349.sh; do [ "$f" -ot mock349_first.log ] || refuse "$f is newer than the first mock"; done
    say "the restart is still being tried"
fi
for f in tiny349.py recount349.py; do
    [ "$f" -ot trial349.log ] && [ "$f" -ot mock349.log ] || refuse "$f is newer than its trial"
    grep -qx "check $D/stage349/$f $(sha $f)" job_tiny349.sh || refuse "job_tiny349.sh names another $f"
done
[ job_tiny349.sh -ot mock349.log ] || refuse "job_tiny349.sh is newer than its trial"
want=$(grep -E '^check ' job_tiny349.sh | grep -v /stage349/)
other=$(remote "cd $REPO && while read -r _ f s; do [ \"\$(sha256sum \"\$f\" 2> /dev/null | cut -c1-12)\" = \"\$s\" ] && echo same || echo \"\$f\"; done" <<< "$want")
[ "$(grep -cx same <<< "$other")" = "$(wc -l <<< "$want")" ] || refuse "other files on the cluster than here: $(grep -vx same <<< "$other" | tr '\n' ' ')"
say "$(wc -l <<< "$want") files on the cluster are the checked ones"
[ "$(remote "ls $R/adni/stage345/DONE_score $R/adni/stage345/boxes/*.npy 2> /dev/null | wc -l" < /dev/null)" = 7 ] || refuse "stage 345's files are not whole"
jobs=$(remote "runai training standard list --project nglazman 2>&1" < /dev/null) || refuse "runai: $(tail -n 1 <<< "$jobs")"
grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs" && refuse "runai is not logged in"
say "checks passed"
[ "${DRY:-0}" = 1 ] && exit 0
grep -q "^The user's OK: .*\"Yes, run the causal test\"" NOTES.md || refuse "the user has not said yes"
for f in tiny349.py recount349.py job_tiny349.sh; do
    [ "$(remote "sha256sum $R/stage349/$f 2> /dev/null" < /dev/null | cut -c1-12)" = "$(sha $f)" ] && continue
    remote "mkdir -p $R/stage349 $R/adni/logs && cat > $R/stage349/$f.new && mv $R/stage349/$f.new $R/stage349/$f" < "$f"
    [ "$(remote "sha256sum $R/stage349/$f" < /dev/null | cut -c1-12)" = "$(sha $f)" ] || refuse "$f was not copied whole"
done
if [ -z "$(remote "tail -n 1 $R/$LOG 2> /dev/null" < /dev/null)" ]; then
    said=$(remote "runai training standard submit burden-s349-tiny --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
        --exclude-node h1 --exclude-node h2 --exclude-node h3 --backoff-limit 20 --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
        --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage349/job_tiny349.sh >> $D/$LOG 2>&1\" 2>&1" < /dev/null) \
        || grep -qi 'already exists' <<< "$said" || refuse "the job was not accepted: $(tail -n 2 <<< "$said" | tr '\n' ' ')"
    say "submitted burden-s349-tiny"
fi
while true; do
    now=$(remote "tail -n 1 $R/$LOG 2> /dev/null | cut -c1-250; echo \"parts \$(ls $R/adni/stage349/parts 2> /dev/null | grep -vc tmp) of 69\"" < /dev/null | tr '\n' ' ')
    [ "$now" = "$old" ] || { say "$now"; old=$now; }
    case "$now" in *"JOB DONE tiny"*) break ;; *"JOB FAILED"*) exit 1 ;; esac
    sleep 30
done
mkdir -p out/logs
for f in stage349/result.json stage349/rule.txt stage349/reader.json stage349/logs/readings.log stage349/logs/recount.log logs/stage349_tiny.log; do
    [ "$(remote "grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/adni/$f" < /dev/null)" = 0 ] || refuse "$f looks like it holds a subject ID"
    case "$f" in *.log) to=out/logs/ ;; *) to=out/ ;; esac
    scp -q -o BatchMode=yes "$HOST:$R/adni/$f" "$to" || refuse "$f was not copied"
done
say "TINY SPOTS DONE, copied back"
cat out/rule.txt out/logs/recount.log

#!/bin/bash
# Stage 345: the check added after its result, one CPU job on the cluster. Copies the two files, submits the job once, waits, copies the group results back.
#   setsid nohup bash -c "$(cat run_control345.sh)" > control_wait.log 2>&1 < /dev/null &
set -uo pipefail
cd /home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage345 || exit 1
HOST=aicheadnode REPO=/nfs/home/nglazman/crl-2/multiview-crl D=out/burden_feasibility_20261102
R=$REPO/$D LOG=adni/logs/stage345_control.log old=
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
grep -qx "check \$S/control345.py $(sha control345.py)" job_control345.sh || refuse "job_control345.sh names another control345.py"
for f in control345.py job_control345.sh; do
    [ "$(remote "sha256sum $R/stage345/$f 2> /dev/null" < /dev/null | cut -c1-12)" = "$(sha $f)" ] && continue
    remote "cat > $R/stage345/$f.new && mv $R/stage345/$f.new $R/stage345/$f" < "$f"
    [ "$(remote "sha256sum $R/stage345/$f" < /dev/null | cut -c1-12)" = "$(sha $f)" ] || refuse "$f was not copied whole"
done
if [ -z "$(remote "tail -n 1 $R/$LOG 2> /dev/null" < /dev/null)" ]; then
    said=$(remote "runai training standard submit burden-s345-control --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
        --exclude-node h1 --exclude-node h2 --exclude-node h3 --backoff-limit 20 --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
        --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage345/job_control345.sh >> $D/$LOG 2>&1\" 2>&1" < /dev/null) \
        || grep -qi 'already exists' <<< "$said" || refuse "the job was not accepted: $(tail -n 2 <<< "$said" | tr '\n' ' ')"
    say "submitted burden-s345-control"
fi
while true; do
    now=$(remote "tail -n 1 $R/$LOG 2> /dev/null | cut -c1-250" < /dev/null)
    [ "$now" = "$old" ] || { say "$now"; old=$now; }
    case "$now" in *"JOB DONE control"*) break ;; *"JOB FAILED"*) exit 1 ;; esac
    sleep 20
done
mkdir -p out/control
for f in control.json control.txt; do
    [ "$(remote "grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/adni/stage345/control/$f" < /dev/null)" = 0 ] || refuse "$f looks like it holds a subject ID"
    scp -q -o BatchMode=yes "$HOST:$R/adni/stage345/control/$f" out/control/
done
say "CONTROL DONE, copied back"
cat out/control/control.txt

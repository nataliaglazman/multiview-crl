#!/bin/bash
# Stage 476: sends one job once, waits for its end, brings back group results only.   bash go476.sh check | train F|I | net F|I      DRY=1 in front: looks only
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd); cd "$S" || exit 1
source "$S/../stage368/resources.sh"
say() { echo "$(date '+%F %H:%M:%S') $*"; }
WHAT=${1:?} ARM=${2:-}
case "$WHAT$ARM" in
    check) NAME=burden-s476-check LOG=stage476_check.log NEEDS=$CPU SCRIPT=job_check476.sh BACK="stage476/rule.txt stage476/rule.json" ;;
    trainF | trainI) NAME=burden-s476-net-$(tr FI fi <<< "$ARM") LOG=stage476_train$ARM.log NEEDS=$GPU SCRIPT="job_train476.sh $ARM 42" BACK="stage476/curves/${ARM}42.json" ;;
    netF | netI) NAME=burden-s476-read-$(tr FI fi <<< "$ARM") LOG=stage476_net$ARM.log NEEDS=$CPU SCRIPT="job_check476.sh $ARM" BACK="stage476/net$ARM/netrule.txt stage476/net$ARM/netrule.json" ;;
    *) echo "check | train F|I | net F|I"; exit 1 ;;
esac
mkdir -p back; exec 9> "lock_$WHAT"; flock -n 9 || { say "another watcher holds the lock"; exit 1; }
sha256sum -c --quiet frozen.sha256 || { say "a frozen file changed"; exit 1; }
if [ "$WHAT" = train ]; then grep -qx "TRAIN $ARM" back/rule.txt 2> /dev/null || { say "the check did not say TRAIN $ARM"; exit 1; }; fi
if ! grep -qxF "$NAME" submitted.txt 2> /dev/null; then
    list=$(remote "runai training standard list --project nglazman 2>&1" < /dev/null) && grep -q Workload <<< "$list" || { say "Run:ai does not answer: stop"; exit 1; }
    grep -q "$NAME " <<< "$list" && { say "$NAME exists already: stop"; exit 1; }
    waiting=$(grep Pending <<< "$list" | grep -oE 'burden-s[0-9]+[a-z0-9-]*' | tr '\n' ' '); [ -z "$waiting" ] || say "also waiting for room: $waiting"
    [ "$(remote "test -e $R/adni/logs/$LOG && echo there || echo none" < /dev/null)" = none ] || { say "$LOG exists or the cluster does not answer: stop"; exit 1; }
    if [ -n "${DRY:-}" ]; then
        remote "ls -d $R/stage476 $R/adni/stage476 2> /dev/null; cd $R; for f in stage418u/score418u.py stage420/read420.py stage415/read415.py stage409b/layers409.py adni/stage418p/targets_local.npz adni/stage418p/shared_local.npz adni/stage418u/local/people.npz adni/stage418u/local/own.npz adni/stage418u/local/wmh.npy adni/stage212/parcels212.npz adni/runs/adni_n4_96_codebatch_predict0_c512_20k_j1p5_aeenc_scanonly_s42/model_20000.pt; do [ -e \$f ] && echo \"there \$f\" || echo \"MISSING \$f\"; done; for s in 418p/exports/X_aimlocal418_small256w0_shared 418p/exports/X_aimlocal418_small256w0 420/exports/X_own256w4 333/exports/X; do f=adni/stage\${s/X/adni_n4_96_codebatch_predict0}_c512_20k_j1p5_aeenc_scanonly_s42_step20000.npz; [ -e \$f ] && echo there \$f || echo MISSING \$f; done" < /dev/null
        say "DRY: would send $NAME ($SCRIPT)"; exit 0
    fi
    if [ "$WHAT" = check ]; then
        [ "$(remote "ls -d $R/stage476 $R/adni/stage476 2> /dev/null | wc -l; ls $R/adni/runs | grep -c aimpairs476" < /dev/null | tr '\n' ' ')" = "0 0 " ] || { say "a folder or run of stage 476 is there already: stop"; exit 1; }
        remote "mkdir $R/stage476 $R/adni/stage476" < /dev/null || exit 1
        files="$(awk '{print $2}' frozen.sha256) frozen.sha256"
        scp -q -o BatchMode=yes $files "$HOST:$R/stage476/" < /dev/null || { say "copy failed"; exit 1; }
        remote "cd $R/stage476 && sha256sum -c --quiet frozen.sha256" < /dev/null || { say "the files were not copied whole"; exit 1; }
        say "files copied and checked"
    fi
    out=$(remote "runai training standard submit $NAME --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $NEEDS --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage476/$SCRIPT >> $D/adni/logs/$LOG 2>&1\"" 2>&1 < /dev/null) || { say "Run:ai refused $NAME: $(tail -n 1 <<< "$out" | cut -c1-200)"; exit 1; }
    echo "$NAME" >> submitted.txt; say "sent $NAME"
fi
shown=0
for ((n = 0; n < 2880; n++)); do
    log=$(remote "cat $R/adni/logs/$LOG 2> /dev/null" < /dev/null | tr -d '\000' | grep -vE '[0-9]{3}_S_[0-9]{3,5}' | cut -c1-300)
    now=$(grep -c . <<< "$log"); [ "$now" -gt "$shown" ] && [ -n "$log" ] && { tail -n +$((shown + 1)) <<< "$log" | grep -E "^[0-9-]+ [0-9:]+ |FAILED"; shown=$now; }
    case "$(tail -n 1 <<< "$log")" in *"JOB DONE"*) end=0; break ;; *"JOB FAILED"*) end=1; break ;; esac
    sleep 30
done
for f in $BACK logs/$LOG; do
    k=$(remote "test -s $R/adni/$f && grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/adni/$f" < /dev/null)
    [ "$k" = 0 ] && scp -q -o BatchMode=yes "$HOST:$R/adni/$f" "back/${f##*/}" < /dev/null || say "not copied: $f (${k:-missing})"
done
say "WATCHER DONE, ${end:-no} end"

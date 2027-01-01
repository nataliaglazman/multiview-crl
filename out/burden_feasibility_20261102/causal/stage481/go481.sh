#!/bin/bash
# Stage 481: sends one job once, waits for its end, brings back group results only.   bash go481.sh step | train | net      DRY=1 in front: looks only
#   step: the strengths and stage 474's step on the network we have; train: as soon as step's pull.txt says TRAIN; net: after the training
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd); cd "$S" || exit 1
source "$S/../stage368/resources.sh"
say() { echo "$(date '+%F %H:%M:%S') $*"; }
WHAT=${1:?step, train or net}
case "$WHAT" in
    step) NAME=burden-s481-step LOG=stage481_step.log NEEDS=$CPU SCRIPT="job_score481.sh step" BACK="stage481/pull.txt stage481/pull.json stage481/step.txt stage481/step.json stage481/recount_step.txt" ;;
    train) NAME=burden-s481-net LOG=stage481_train.log NEEDS=$GPU SCRIPT="job_train481.sh 42" BACK="stage481/curves/B42.json" ;;
    net) NAME=burden-s481-read LOG=stage481_net.log NEEDS=$CPU SCRIPT="job_score481.sh net" BACK="stage481/net.txt stage481/net.json stage481/recount_net.txt" ;;
    *) echo "step | train | net"; exit 1 ;;
esac
mkdir -p back; exec 9> "lock_$WHAT"; flock -n 9 || { say "another watcher holds the lock"; exit 1; }
sha256sum -c --quiet frozen.sha256 || { say "a frozen file changed"; exit 1; }
there() { [ "$(remote "test -s $R/adni/stage481/$1 && echo there || echo none" < /dev/null)" = there ]; }
if [ "$WHAT" = train ] && [ -z "${DRY:-}" ]; then
    for ((n = 0; n < 240; n++)); do there pull.txt && break; sleep 15; done
    scp -q -o BatchMode=yes "$HOST:$R/adni/stage481/pull.txt" back/pull.txt < /dev/null || { say "no pull.txt: stop"; exit 1; }
    head -n 1 back/pull.txt | grep -q '^TRAIN at t = ' || { say "$(head -n 1 back/pull.txt): nothing is trained"; exit 1; }
    say "$(head -n 1 back/pull.txt)"
fi
if [ "$WHAT" = net ] && [ -z "${DRY:-}" ]; then there DONE_B42 || { say "the training is not done: stop"; exit 1; }; fi
if ! grep -qxF "$NAME" submitted.txt 2> /dev/null; then
    list=$(remote "runai training standard list --project nglazman 2>&1" < /dev/null) && grep -q Workload <<< "$list" || { say "Run:ai does not answer: stop"; exit 1; }
    grep -q "$NAME " <<< "$list" && { say "$NAME exists already: stop"; exit 1; }
    waiting=$(grep Pending <<< "$list" | grep -oE 'burden-s[0-9]+[a-z0-9-]*' | tr '\n' ' '); [ -z "$waiting" ] || say "also waiting for room: $waiting"
    [ "$(remote "test -e $R/adni/logs/$LOG && echo there || echo none" < /dev/null)" = none ] || { say "$LOG exists or the cluster does not answer: stop"; exit 1; }
    if [ -n "${DRY:-}" ]; then
        remote "ls -d $R/stage481 $R/adni/stage481 2> /dev/null; cd $R; (cd stage476 && sha256sum -c --quiet frozen.sha256 && echo 'stage 476 programs as frozen'); for f in stage418u/frozen_u.sha256 stage418u/groups419.json stage420/read420.py stage409b/layers409.py stage301/run_resumable.sh stage305/region305.py adni/stage476/asked_F.npz adni/stage476/local/set_F.npz adni/stage476/local/set_plain.npz adni/stage418u/local/people.npz adni/stage418u/local/own.npz adni/stage418u/local/wmh.npy adni/stage212/parcels212.npz adni/bank_n4_96/train_t1.npy adni/runs/adni_n4_96_codebatch_predict0_c512_20k_j1p5_aeenc_scanonly_s42/report.json; do [ -e \$f ] && echo \"there \$f\" || echo \"MISSING \$f\"; done; for s in 476/exports/X_aimpairs476F 418p/exports/X_aimlocal418_small256w0_shared 418p/exports/X_aimlocal418_small256w0 420/exports/X_own256w4 333/exports/X; do f=adni/stage\${s/X/adni_n4_96_codebatch_predict0}_c512_20k_j1p5_aeenc_scanonly_s42_step20000.npz; [ -e \$f ] && echo there \$f || echo MISSING \$f; done" < /dev/null
        say "DRY: would send $NAME ($SCRIPT)"; exit 0
    fi
    if [ "$WHAT" = step ]; then
        [ "$(remote "ls -d $R/stage481 $R/adni/stage481 2> /dev/null | wc -l; ls $R/adni/runs | grep -c aimalign481" < /dev/null | tr '\n' ' ')" = "0 0 " ] || { say "a folder or run of stage 481 is there already: stop"; exit 1; }
        remote "mkdir $R/stage481 $R/adni/stage481" < /dev/null || exit 1
        files="$(awk '{print $2}' frozen.sha256) frozen.sha256"
        scp -q -o BatchMode=yes $files "$HOST:$R/stage481/" < /dev/null || { say "copy failed"; exit 1; }
        remote "cd $R/stage481 && sha256sum -c --quiet frozen.sha256" < /dev/null || { say "the files were not copied whole"; exit 1; }
        say "files copied and checked"
    fi
    out=$(remote "runai training standard submit $NAME --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $NEEDS --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage481/$SCRIPT >> $D/adni/logs/$LOG 2>&1\"" 2>&1 < /dev/null) || { say "Run:ai refused $NAME: $(tail -n 1 <<< "$out" | cut -c1-200)"; exit 1; }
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
[ "${end:-1}" = 0 ]

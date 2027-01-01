#!/bin/bash
# Stage 493, part 2: sends the one training job (seed 42) once, waits for its end, brings back group results only.   bash go493t.sh [SEED]      DRY=1 in front: looks only
# Seeds 1 and 2 need the file approved_s1 or approved_s2 in this folder: Natalia's own yes, with its date and words.
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd); cd "$S" || exit 1
source "$S/../stage368/resources.sh"
s=${1:-42} J=burden-s493-net1mm-s${1:-42}
say() { echo "$(date '+%F %H:%M:%S') $*"; }
case "$s" in 42) yes= ;; 1|2) [ -s approved_s$s ] || { say "seed $s has no yes"; exit 1; }; yes=approved_s$s ;; *) exit 1 ;; esac
mkdir -p back; exec 9> lock_net_s$s; flock -n 9 || { say "another watcher holds the lock"; exit 1; }
sha256sum -c --quiet frozen2.sha256 && sha256sum -c --quiet frozen.sha256 || { say "a frozen file changed"; exit 1; }
if ! grep -qxF "$J" submitted.txt 2> /dev/null; then
    list=$(remote "runai training standard list --project nglazman 2>&1" < /dev/null) && grep -q Workload <<< "$list" || { say "Run:ai does not answer: stop"; exit 1; }
    grep -q "$J" <<< "$list" && { say "a job $J exists already: stop"; exit 1; }
    need="stage476/frozen.sha256 stage481/frozen.sha256 stage493/frozen.sha256 stage421/local421.py stage421/warm.py stage421/boxes421.npz stage276/warm.py stage276/export276.py stage90/adni_width.py adni/stage493/asked_D.npz adni/bank_n4_192/train_t1.npy adni/runs/adni_n4_192_codebatch_predict0_c512_20k_j3_aeenc5_scanonly_s$s/report.json"
    missing=$(remote "cd $R; for f in $need; do [ -s \$f ] || echo \$f; done; ls -d adni/runs/*aimalign493*_s$s* adni/logs/*493*_s$s.log 2> /dev/null | sed 's/^/ALREADY THERE: /'" < /dev/null) || { say "the cluster does not answer: stop"; exit 1; }
    [ -z "$missing" ] || { say "missing, or there already: $missing"; exit 1; }
    [ -z "${DRY:-}" ] || { say "DRY: everything is there; would send $J with $GPU"; exit 0; }
    [ -e frozen2_at.txt ] || { say "the rules are not frozen"; exit 1; }
    scp -q -o BatchMode=yes $(awk '{print $2}' frozen2.sha256) frozen2.sha256 $yes "$HOST:$R/stage493/" < /dev/null && remote "cd $R/stage493 && sha256sum -c --quiet frozen2.sha256 && mkdir -p $R/adni/stage493/net" < /dev/null || { say "the files were not copied whole"; exit 1; }
    say "files copied and checked"
    look() { [ "$(timeout 20 ssh -o BatchMode=yes -o ConnectTimeout=10 "$HOST" 'timeout 3 bash -c "exec 3<>/dev/tcp/10.102.5.216/443" 2> /dev/null && echo open || echo shut' < /dev/null)" = open ]; }
    for ((n = 0; n < 1200; n++)); do look && sleep 3 && look && break; sleep 3; done   # the job service drops out on and off; without it a job is taken but not started
    look || { say "the job service did not answer for an hour: nothing sent"; exit 1; }
    out=$(remote "runai training standard submit $J --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $GPU --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage493/job_train493.sh $s >> $D/adni/logs/stage493_net_s$s.log 2>&1\" 2>&1" < /dev/null) \
        || { say "could not send $J: $(tail -n 1 <<< "$out" | cut -c1-200)"; exit 1; }
    echo "$J" >> submitted.txt; say "sent $J"
fi
shown=0 end= L=$R/adni/logs/stage493_net_s$s.log T=$R/adni/logs/adni_n4_192_codebatch_predict0_aimalign493_c512_20k_j3_aeenc5_scanonly_s$s.log
for ((n = 0; n < 1440; n++)); do
    log=$(remote "cat $L 2> /dev/null" < /dev/null | tr -d '\000' | grep -vE '[0-9]{3}_S_[0-9]{3,5}' | cut -c1-300)
    now=$(grep -c . <<< "$log"); [ "$now" -gt "$shown" ] && [ -n "$log" ] && { tail -n +$((shown + 1)) <<< "$log"; shown=$now; }
    [ $((n % 15)) = 14 ] && { at=$(remote "grep -aE 's/step\$|^gate M|^second task' $T 2> /dev/null | tail -n 3" < /dev/null | tr '\n' ';' | cut -c1-330); [ -n "$at" ] && say "$at"; }
    case "$(tail -n 1 <<< "$log")" in *"JOB DONE"*) end=done; break ;; *"JOB FAILED"*) end=failed; break ;; esac
    sleep 60
done
f=curves/s$s.json; k=$(remote "test -s $R/adni/stage493/net/$f && grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/adni/stage493/net/$f" < /dev/null)
[ "$k" = 0 ] && scp -q -o BatchMode=yes "$HOST:$R/adni/stage493/net/$f" "back/net_curves_s$s.json" < /dev/null || say "not copied: $f (${k:-missing})"
[ "$(remote "grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $L" < /dev/null)" = 0 ] && scp -q -o BatchMode=yes "$HOST:$L" back/ < /dev/null
say "WATCHER DONE, seed $s: ${end:-no end}"
[ "$end" = done ]

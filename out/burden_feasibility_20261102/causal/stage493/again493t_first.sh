#!/bin/bash
# Stage 493, part 2: sends copies 1 and 2 once more if they have not started by 22:00 GMT on 31 Dec 2026 (Natalia's yes: approved_again).   bash again493t.sh      DRY=1 in front: looks only, at once
# Their first jobs (20:26) left Run:ai's list without a pod or a log. The same names again, so that the cluster can't hold two jobs of one copy, and the same command as go493t.sh, which stays frozen and keeps watching the logs.
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd); cd "$S" || exit 1
source "$S/../stage368/resources.sh"
say() { echo "$(date '+%F %H:%M:%S') $*"; }
exec 9> lock_again; flock -n 9 || { say "already running"; exit 1; }
[ -s approved_again ] && [ -e frozen2_at.txt ] && sha256sum -c --quiet frozen2.sha256 || { say "no yes, or a frozen file changed"; exit 1; }
state() {  # COPY -> started | listed STATUS | gone | unknown; anything unclear is unknown, and then nothing is sent
    local out
    out=$(remote "if [ -e $R/adni/logs/stage493_net_s$1.log ] || [ -e $R/adni/stage493/net/seconds_s$1 ]; then echo started; exit; fi
        l=\$(timeout 40 runai training standard list --project nglazman 2>&1); grep -q 'burden-s493-net1mm-s42 ' <<< \"\$l\" || { echo unknown; exit; }
        a=\$(grep 'burden-s493-net1mm-s$1 ' <<< \"\$l\"); [ -n \"\$a\" ] && echo \"listed \$(awk '{print \$4}' <<< \"\$a\")\" || echo gone" < /dev/null)
    echo "${out:-unknown}"
}
steady() { [ "$(remote 'for i in 1 2 3 4 5; do timeout 3 bash -c "exec 3<>/dev/tcp/10.102.5.216/443" 2> /dev/null || { echo shut; exit; }; sleep 3; done; echo open' < /dev/null)" = open ]; }   # five looks in a row
[ -n "${DRY:-}" ] || while [ "$(date -u +%Y%m%d%H%M)" -lt 202612312200 ]; do sleep 15; done
for s in 1 2; do
    J=burden-s493-net1mm-s$s
    line="runai training standard submit $J --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $GPU --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage493/job_train493.sh $s >> $D/adni/logs/stage493_net_s$s.log 2>&1\""
    grep -qxF "$J" submitted_again.txt 2> /dev/null && { say "$J was sent again before"; continue; }
    for ((n = 0; n < 400; n++)); do   # up to about three hours
        steady || { sleep 5; continue; }
        at=$(state $s)
        case "$at" in
            started) say "copy $s has started by itself: not sent"; continue 2 ;;
            listed*) say "copy $s is back in the list ($at): not sent"; continue 2 ;;
            gone) ;;
            *) sleep 20; continue ;;
        esac
        [ -n "${DRY:-}" ] && { say "DRY: copy $s has no log and is not in the list, the job service is steady after $((n + 1)) tries; would send:"; echo "$line"; continue 2; }
        out=$(remote "$line 2>&1" < /dev/null) || { say "could not send $J: $(tail -n 1 <<< "$out" | cut -c1-200)"; exit 1; }
        echo "$J" >> submitted_again.txt; say "sent again: $J"; continue 2
    done
    say "copy $s: not sent, the job service was never steady"
done
[ -n "${DRY:-}" ] && exit 0
sleep 90; for s in 1 2; do say "copy $s: $(state $s)"; done
say "SENDER DONE"

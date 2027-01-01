#!/bin/bash
# Stage 487: the cluster's job service is up for two minutes and down for about five (since 09:37 GMT, 31 Dec). Copies the files, waits until the service has just opened, sends both jobs once and looks whether they get a pod. No second try.
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd); cd "$S" || exit 1
source "$S/../stage368/resources.sh"
say() { echo "$(date '+%F %H:%M:%S') $*"; }
exec 9> lock_send; flock -n 9 || { say "another sender holds the lock"; exit 1; }
[ ! -s submitted.txt ] || { say "sent already: $(tr '\n' ' ' < submitted.txt)"; exit 1; }
DRY=1 bash go487.sh > dry.log 2>&1 || { say "not everything is there: $(tail -n 1 dry.log)"; exit 1; }
remote "mkdir $R/stage487 $R/adni/stage487" < /dev/null && scp -q -o BatchMode=yes $(awk '{print $2}' frozen.sha256) frozen.sha256 "$HOST:$R/stage487/" < /dev/null && remote "cd $R/stage487 && sha256sum -c --quiet frozen.sha256" < /dev/null || { say "the files were not copied whole"; exit 1; }
say "files copied and checked"
look() { [ "$(timeout 20 ssh -o BatchMode=yes -o ConnectTimeout=10 aicheadnode 'timeout 3 bash -c "exec 3<>/dev/tcp/10.102.5.216/443" 2> /dev/null && echo open || echo shut' < /dev/null)" = open ]; }
shut=0; end=$(($(date +%s) + 3600))
while :; do
    if look; then [ $shut -ge 2 ] && break; else shut=$((shut + 1)); fi   # the start of a window, not its end
    [ "$(date +%s)" -lt $end ] || { say "no opening in an hour: nothing sent"; exit 1; }
    sleep 3
done
say "the service has just opened"
for s in 1 2; do
    out=$(remote "runai training standard submit burden-s487-net-s$s --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $GPU --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage487/job487.sh $s >> $D/adni/logs/stage487_s$s.log 2>&1\"" 2>&1 < /dev/null) || { say "Run:ai refused burden-s487-net-s$s: $(tail -n 1 <<< "$out" | cut -c1-200)"; continue; }
    echo "burden-s487-net-s$s" >> submitted.txt; say "sent burden-s487-net-s$s"
done
for ((n = 0; n < 18; n++)); do
    sleep 10
    for s in 1 2; do say "seed $s: $(remote "head -n 1 $R/adni/logs/stage487_s$s.log 2> /dev/null | cut -c1-120; runai training standard describe burden-s487-net-s$s --project nglazman 2>&1 | grep -E '^Phase|webhook|^ burden-s487' | cut -c1-200" < /dev/null | tr '\n' ' ' | tr -s ' ')"; done | tee pods.log
    [ "$(grep -c START pods.log)" = 2 ] && { say "SENT: both run"; exit 0; }
done
say "SENT, but not both run after three minutes"; exit 1

#!/bin/bash
# Stage 493, part 2: sends copies 1 and 2 once more (Natalia's yes: approved_again).   bash again493t.sh      DRY=1 in front: looks only
# Second version, 31 Dec 2026, 22:08 GMT. The first (again493t_first.sh) kept the old names and was refused at 22:04, nothing was created: Run:ai deleted both first jobs at 20:48:38 but keeps their names.
# They had failed because the job service refused the connection at the moment the cluster picked them up, so they can't start any more. Hence new names (-b); the same command as in the frozen go493t.sh, which keeps watching the logs.
# The service answers for about 2 minutes, then refuses for about 5; the cluster picks jobs up every 20 seconds. So both are sent right after the service comes back.
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd); cd "$S" || exit 1
source "$S/../stage368/resources.sh"
say() { echo "$(date '+%F %H:%M:%S') $*"; }
exec 9> lock_again; flock -n 9 || { say "already running"; exit 1; }
[ -s approved_again ] && [ -e frozen2_at.txt ] && sha256sum -c --quiet frozen2.sha256 || { say "no yes, or a frozen file changed"; exit 1; }
[ "$(date -u +%Y%m%d%H%M)" -ge 202612312200 ] || { say "not before 22:00 GMT"; exit 1; }
state() {  # COPY -> free, only if nothing of it has started, no job of it is listed and its first job is deleted
    remote "if [ -e $R/adni/logs/stage493_net_s$1.log ] || [ -e $R/adni/stage493/net/seconds_s$1 ]; then echo started; exit; fi
        l=\$(timeout 40 runai training standard list --project nglazman 2>&1); grep -q 'burden-s493-net1mm-s42 ' <<< \"\$l\" || { echo unknown; exit; }
        grep -q 'burden-s493-net1mm-s$1[ -]' <<< \"\$l\" && { echo listed; exit; }
        d=\$(timeout 40 runai workload list --project nglazman --deleted 2>&1); grep -q 'burden-s493-net1mm-s$1 ' <<< \"\$d\" && echo free || echo 'first job not deleted'" < /dev/null
}
back() {  # true when the service has just come back: a refusal, then three answers in a row, a second apart
    [ "$(remote 'shut=0; n=0; for i in $(seq 1 600); do if timeout 1 bash -c "exec 3<>/dev/tcp/10.102.5.216/443" 2> /dev/null; then n=$((n + 1)); [ $shut = 1 ] && [ $n -ge 3 ] && { echo open; exit; }; else shut=1; n=0; fi; sleep 1; done; echo no' < /dev/null)" = open ]
}
for s in 1 2; do
    grep -qxF "burden-s493-net1mm-s$s-b" submitted_again.txt 2> /dev/null && { say "copy $s was sent again before: stop"; exit 1; }
    at=$(state $s); [ "$at" = free ] || { say "copy $s: ${at:-no answer}: nothing sent"; exit 1; }
    say "copy $s: nothing has started, its first job is deleted"
done
if [ -z "${DRY:-}" ]; then
    for ((n = 0; n < 9; n++)); do back && break; done; [ $n -lt 9 ] || { say "the job service never came back: nothing sent"; exit 1; }
    say "the job service has just come back"
fi
for s in 1 2; do
    J=burden-s493-net1mm-s$s-b
    line="runai training standard submit $J --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $GPU --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage493/job_train493.sh $s >> $D/adni/logs/stage493_net_s$s.log 2>&1\""
    [ -n "${DRY:-}" ] && { say "DRY: would send"; echo "$line"; continue; }
    echo "$J" >> submitted_again.txt   # before the call: whatever happens, never a second time
    out=$(remote "$line 2>&1" < /dev/null) && say "sent $J" || say "could not send $J: $(tail -n 1 <<< "$out" | cut -c1-300)"
done
[ -n "${DRY:-}" ] && exit 0
for wait in 45 60; do
    sleep $wait
    remote "f=\$(mktemp); timeout 50 runai workload list --project nglazman --raw --json > \$f 2>&1; python3 - \$f <<'P'
import json, sys
d = json.load(open(sys.argv[1])); d = d if isinstance(d, list) else d.get('workloads') or d.get('items') or []
for w in d:
    a = {**(w.get('metadata') or w.get('meta') or {}), **{k: v for k, v in w.items() if not isinstance(v, (dict, list))}}
    if str(a.get('name')).endswith('-b') and 's493' in a['name']: print(a['name'], a.get('phase'), a.get('createdAt'), ' '.join(str(a.get('phaseMessage') or '').split())[:230])
P
rm -f \$f" < /dev/null | sed "s/^/$(date +%T) /"
done
say "SENDER DONE"

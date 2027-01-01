#!/bin/bash
# Sends the one processor job, once, and only after Natalia's yes.   bash go496.sh dry   every check, nothing sent   |   bash go496.sh send   |   bash go496.sh fetch   waits for the end, brings back group results only
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd); cd "$S" || exit 1
source /home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage368/resources.sh; CPU="$CPU --exclude-node dgxa100-c"
JOB=burden-s496 LOG=stage496.log FILES="RULES.md known.json say2mm.npz heads496.py score496.py recount496.py job496.sh needs.txt" IDS='[0-9]{3}_S_[0-9]{3,5}'
sha256sum -c --quiet frozen.sha256 frozen_here.sha256 && [ -s frozen_at.txt ] && [ -s needs.txt ] || { echo "not frozen, or a frozen file changed"; exit 1; }
for f in $FILES; do grep -q " $f$" frozen.sha256 || { echo "$f is not frozen"; exit 1; }; done
case "${1:-}" in
dry|send)
    [ -e submitted.txt ] && { echo "sent before"; exit 1; }
    bad=$(remote "cd $R && while read -r want file; do [ \"\$(sha256sum \$file 2> /dev/null | cut -c1-12)\" = \"\$want\" ] || echo \$file; done; ls -d stage496 adni/stage496 2> /dev/null | sed 's/^/there already: /'" < needs.txt) || { echo "the cluster does not answer"; exit 1; }
    [ -z "$bad" ] || { echo "missing, changed or there already: $bad"; exit 1; }
    echo "files on the cluster: $(wc -l < needs.txt) as checked"
    jobs=$(remote "runai training standard list --project nglazman 2>&1" < /dev/null); grep -q Workload <<< "$jobs" || { echo "Run:ai does not answer: $(tail -n 1 <<< "$jobs" | cut -c1-160)"; exit 1; }
    grep -q "$JOB" <<< "$jobs" && { echo "the job exists already"; exit 1; }
    [ "$1" = dry ] && { echo "all checks pass, nothing sent"; exit 0; }
    remote "mkdir $R/stage496" < /dev/null || exit 1
    for f in $FILES frozen.sha256; do
        scp -q -o BatchMode=yes "$f" "$HOST:$R/stage496/$f" < /dev/null && [ "$(remote "sha256sum $R/stage496/$f" < /dev/null | cut -c1-64)" = "$(sha256sum "$f" | cut -c1-64)" ] || { echo "$f not copied whole"; exit 1; }
    done
    echo "$JOB $(date '+%F %T')" >> submitted.txt
    remote "runai training standard submit $JOB --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $CPU --backoff-limit 3 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage496/job496.sh >> $D/adni/logs/$LOG 2>&1\"" 2>&1 < /dev/null | tail -n 1 | cut -c1-160;;
fetch)
    shown=0 end=
    for ((n = 0; n < 1200; n++)); do
        log=$(remote "cat $R/adni/logs/$LOG 2> /dev/null" < /dev/null | tr -d '\000' | grep -vE "$IDS" | cut -c1-300)
        now=$(grep -c . <<< "$log"); [ -n "$log" ] && [ "$now" -gt "$shown" ] && { tail -n +$((shown + 1)) <<< "$log"; shown=$now; }
        case "$(tail -n 1 <<< "$log")" in *"JOB DONE"*) end=0; break;; *"JOB FAILED"*) end=1; break;; esac
        sleep 10
    done
    mkdir -p back
    for f in stage496/answer.txt stage496/answer.json stage496/again.json stage496/again_codes.json stage496/heads.json logs/$LOG; do
        k=$(remote "test -s $R/adni/$f && grep -a -c -E '$IDS' $R/adni/$f" < /dev/null)
        [ "$k" = 0 ] && scp -q -o BatchMode=yes "$HOST:$R/adni/$f" "back/${f##*/}" < /dev/null || echo "not copied: $f (${k:-missing})"
    done
    echo "end ${end:-not seen}"; [ "${end:-1}" = 0 ];;
*) echo "dry, send or fetch"; exit 1;;
esac

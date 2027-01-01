#!/bin/bash
# Stage 498 inside burden-s355-recount2, a job of Natalia's that is up and idle. Only after their yes, and after stage 496 is done.
#   bash inside498.sh dry     every check, nothing copied or started      run     copies, starts it once, waits, brings back group results only      watch     only waits and brings back
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd); cd "$S" || exit 1
source /home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage368/resources.sh
JOB=burden-s355-recount2 LOG=stage498.log FILES="RULES.md known.json merged498.py recount498.py job498.sh start498.sh needs.txt" IDS='[0-9]{3}_S_[0-9]{3,5}'
sha256sum -c --quiet frozen.sha256 frozen_here.sha256 && [ -s frozen_at.txt ] || { echo "not frozen, or a frozen file changed"; exit 1; }
case "${1:-}" in dry|run)
    bad=$(remote "cd $R && while read -r want file; do [ \"\$(sha256sum \$file 2> /dev/null | cut -c1-12)\" = \"\$want\" ] || echo \$file; done; ls -d stage498 adni/stage498 2> /dev/null | sed 's/^/there already: /'" < needs.txt) || { echo "no answer from the cluster"; exit 1; }
    [ -z "$bad" ] || { echo "missing, changed or there already: $bad"; exit 1; }
    remote "tail -n 1 $R/adni/logs/stage496.log | grep -q 'JOB DONE' && head -n 1 $R/adni/stage496/answer.txt | grep -q 'GATES PASS' && grep -q '\"ok\": true' $R/adni/stage496/again.json" < /dev/null || { echo "stage 496 is not done, or a gate of it failed"; exit 1; }
    remote "timeout 60 runai training standard list --project nglazman 2>&1" < /dev/null | grep -q "$JOB .*Running" || { echo "$JOB is not seen running"; exit 1; }
    [ "$1" = dry ] && { echo "all checks pass, nothing copied or started"; exit 0; }
    remote "mkdir $R/stage498" < /dev/null || exit 1
    for f in $FILES frozen.sha256; do
        scp -q -o BatchMode=yes "$f" "$HOST:$R/stage498/$f" < /dev/null && [ "$(remote "sha256sum $R/stage498/$f" < /dev/null | cut -c1-64)" = "$(sha256sum "$f" | cut -c1-64)" ] || { echo "$f not copied whole"; exit 1; }
    done
    out=$(remote "timeout 60 runai training standard exec $JOB --project nglazman -- bash $REPO/$D/stage498/start498.sh" < /dev/null 2>&1); tail -n 1 <<< "$out" | cut -c1-200
    grep -q '^started in' <<< "$out" || { echo "not seen to start. Look at adni/logs/$LOG: if it grows, it runs: bash inside498.sh watch"; exit 1; };;
watch) ;;
*) echo "dry, run or watch"; exit 1;;
esac
shown=0 end=
for ((n = 0; n < 600; n++)); do
    log=$(remote "cat $R/adni/logs/$LOG 2> /dev/null" < /dev/null | tr -d '\000' | grep -vE "$IDS" | cut -c1-300)
    now=$(grep -c . <<< "$log"); [ -n "$log" ] && [ "$now" -gt "$shown" ] && { tail -n +$((shown + 1)) <<< "$log"; shown=$now; }
    case "$(tail -n 1 <<< "$log")" in *"JOB DONE"*) end=0; break;; *"JOB FAILED"*) end=1; break;; esac
    sleep 8
done
mkdir -p back
for f in stage498/answer.txt stage498/answer.json stage498/again.json stage498/people.json logs/$LOG; do
    k=$(remote "test -s $R/adni/$f && grep -a -c -E '$IDS' $R/adni/$f" < /dev/null)
    [ "$k" = 0 ] && scp -q -o BatchMode=yes "$HOST:$R/adni/$f" "back/${f##*/}" < /dev/null || echo "not copied: $f (${k:-missing})"
done
echo "end ${end:-not seen}"; [ "${end:-1}" = 0 ]

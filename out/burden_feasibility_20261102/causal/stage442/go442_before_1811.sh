#!/bin/bash
# Stage 442 (rules: RULES.md): sends the training jobs, each once. Approved by Natalia 29 Dec 2026 17:17:37 GMT, at most 12 GPU hours.
#   DRY=1 bash go442.sh first|rest    every check, nothing copied or sent          bash go442.sh first|rest
# first: CF 42 and AF 42. rest: CF 1, 2, AF 1, 2, AP and CS, only once both of those have passed step 200 and all twelve, at the measured speed, take under 11.5 hours; if not, CF and AF alone (say couple). A name goes into submitted.txt once the job is there, and a name in it is never sent again.
set -uo pipefail
cd "$(dirname "$0")" || exit 1
source ../stage368/resources.sh
say() { echo "$(date '+%F %H:%M:%S') $*"; }
halt() { say "STOPS: $*"; exit 1; }
WHAT=${1:-}
case "$WHAT" in first) RUNS="CF_42 AF_42" ;; couple) RUNS="CF_1 CF_2 AF_1 AF_2" ;; rest) RUNS="CF_1 CF_2 AF_1 AF_2 AP_42 AP_1 AP_2 CS_42 CS_1 CS_2" ;; *) halt "say first, couple or rest" ;; esac
exec 9> go.lock; flock -n 9 || halt "another one is running"
sha256sum -c tested.sha256 > /dev/null 2>&1 || halt "not rehearsed, or a file changed after the rehearsal"
touch submitted.txt
FILES="RULES.md check442run.py whole442.py warm.py move442.py disturb442.py saved442.txt job_train442.sh"
if ! [ -s copied.txt ]; then
    [ "$(remote "test -e $R/stage442 -o -e $R/adni/stage442 && echo there || echo none")" = none ] || halt "the cluster has a stage 442 already, or does not answer"
    list=$( { grep -ohE 'stage[0-9a-z/_]+\.[a-z]+:[0-9a-f]{12}' job_train442.sh | grep -v '^stage442/' | sed 's#:# #'; grep -v scanner_groups saved442.txt | sed 's#^#adni/#'; } | sort -u)
    bad=$(ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "cd $R; while read -r f h; do [ \"\$(sha256sum \$f 2> /dev/null | cut -c1-12)\" = \$h ] || echo \$f; done; echo checked" <<< "$list") || halt "the cluster does not answer"
    [ "$bad" = checked ] || halt "not the checked files on the cluster: $(echo $bad | cut -c1-300)"
    say "$(wc -l <<< "$list") files on the cluster are the checked ones"
    if [ -z "${DRY:-}" ]; then
        remote "mkdir $R/stage442 $R/adni/stage442 && chmod 700 $R/adni/stage442" || halt "no folder on the cluster"
        for f in $FILES; do scp -q -o BatchMode=yes "$f" "$HOST:$R/stage442/$f" || halt "$f not copied"; [ "$(remote "sha256sum $R/stage442/$f" | cut -c1-64)" = "$(sha256sum "$f" | cut -c1-64)" ] || halt "$f was not copied whole"; done
        f=/data/natalia/stage442/local/scanner_groups.npz; scp -q -o BatchMode=yes "$f" "$HOST:$R/adni/stage442/" && [ "$(remote "sha256sum $R/adni/stage442/scanner_groups.npz" | cut -c1-64)" = "$(sha256sum "$f" | cut -c1-64)" ] || halt "the scanner table was not copied whole"
        date '+%F %T' > copied.txt; say "files copied and checked"
    fi
fi
if [ "$WHAT" != first ] && [ -z "${DRY:-}" ]; then
    for x in cf af; do
        line=$(remote "grep -a 's/step' $R/adni/stage442/logs/*s442${x}_*_s42.log 2> /dev/null | tail -n 1"); n=$(awk '{print $2}' <<< "$line"); t=$(grep -oE '[0-9.]+s/step' <<< "$line" | tr -d 's/tep')
        [ "${n:-0}" -ge 200 ] || halt "$x 42 is at step ${n:-none}, not past 200"; eval "$x=$t"
    done
    # CS is counted at stage 404's own .24 s a step, AP at AF's speed; 4 minutes a run for everything beside the steps
    total=$(awk -v c=$cf -v a=$af 'BEGIN {printf "%.2f", (3 * 6700 * (c + .24) + 6 * 13300 * a + 12 * 240) / 3600}'); say "CF $cf s, AF $af s a step; all twelve would take $total GPU hours"
    awk -v c=$cf -v a=$af 'BEGIN {exit !(6700 * c + 240 < 5400 && 13300 * a + 240 < 6600)}' || halt "a run would not fit its limit"
    [ "$WHAT" = couple ] || awk -v t=$total 'BEGIN {exit !(t < 11.5)}' || halt "all twelve do not fit"
fi
for x in $RUNS; do
    name=burden-s442-${x,,}; name=${name//_/-} log=stage442_${x,,}.log
    grep -qxF "$name" submitted.txt && { say "$name was already sent"; continue; }
    [ "$(wc -l < submitted.txt)" -lt 12 ] || halt "twelve runs are the most"
    jobs=$(remote "runai training standard list --project nglazman 2>&1") && grep -q Workload <<< "$jobs" || halt "Run:ai does not answer (login expired?)"
    grep -q "$name " <<< "$jobs" && halt "$name exists already"
    cmd="runai training standard submit $name --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $GPU --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage442/job_train442.sh ${x/_/ } >> $D/adni/logs/$log 2>&1\""
    [ -n "${DRY:-}" ] && { say "DRY, would send: $cmd"; continue; }
    out=$(remote "$cmd" 2>&1) || halt "$name was not taken: $(tail -n 1 <<< "$out" | cut -c1-200)"
    echo "$name" >> submitted.txt; say "sent $name"
done
say "${DRY:+DRY }END"

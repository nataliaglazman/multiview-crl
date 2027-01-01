#!/bin/bash
# Stage 442 (rules: RULES.md): sends the training jobs, each once. Approved by Natalia 29 Dec 2026 17:17:37 GMT, at most 12 GPU hours.
#   DRY=1 bash go442.sh first|couple|described|last    every check, nothing copied or sent          bash go442.sh first|couple|described|last
# first: CF 42 and AF 42. couple: CF and AF, 1 and 2, once both of those have passed step 200. described: CS 42, CS 1, AP 42; last: AP 1 (RULES_ADD.md; Natalia 18:10:24 GMT), only if all ten runs, at the measured speeds, take under 11.5 hours. A name goes into submitted.txt once the job is there, and a name in it is never sent again.
set -uo pipefail
cd "$(dirname "$0")" || exit 1
source ../stage368/resources.sh
say() { echo "$(date '+%F %H:%M:%S') $*"; }
halt() { say "STOPS: $*"; exit 1; }
WHAT=${1:-}
case "$WHAT" in first) RUNS="CF_42 AF_42" ;; couple) RUNS="CF_1 CF_2 AF_1 AF_2" ;; described) RUNS="CS_42 CS_1 AP_42" ;; last) RUNS="AP_1" ;; *) halt "say first, couple, described or last" ;; esac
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
if [ "$WHAT" = couple ] && [ -z "${DRY:-}" ]; then
    for x in cf af; do
        line=$(remote "grep -a 's/step' $R/adni/stage442/logs/*s442${x}_*_s42.log 2> /dev/null | tail -n 1"); n=$(awk '{print $2}' <<< "$line"); t=$(grep -oE '[0-9.]+s/step' <<< "$line" | tr -d 's/tep')
        [ "${n:-0}" -ge 200 ] || halt "$x 42 is at step ${n:-none}, not past 200"; eval "$x=$t"
    done
    # CS is counted at stage 404's own .24 s a step, AP at AF's speed; 4 minutes a run for everything beside the steps
    total=$(awk -v c=$cf -v a=$af 'BEGIN {printf "%.2f", (3 * 6700 * (c + .24) + 6 * 13300 * a + 12 * 240) / 3600}'); say "CF $cf s, AF $af s a step; all twelve would take $total GPU hours"
    awk -v c=$cf -v a=$af 'BEGIN {exit !(6700 * c + 240 < 5400 && 13300 * a + 240 < 6600)}' || halt "a run would not fit its limit"
fi
if [ "$WHAT" = described ] || [ "$WHAT" = last ]; then  # RULES_ADD.md, 1: the hours of all ten runs, each at its own speed (.24 s for a CS and .33 s for an AP not measured yet), and 4 minutes a run for everything beside the steps
    said=$(remote "cd $R/adni/stage442/logs; for f in *s442*_s*.log; do echo \"\$f \$(grep -a 's/step' \$f | tail -n 1 | grep -oE '[0-9.]+s/step' | tr -d 's/tep')\"; done") || halt "the cluster does not answer"
    total=$(awk -v last=$WHAT '{k = substr($1, 16, 2); steps = /uniform/ ? 13300 : 6700; n[k]++; if (NF < 2) bad = 1; t += steps * $2 + 240; if (k == "ap") ap = $2}
        END {if (bad || n["cf"] != 3 || n["af"] != 3 || (last == "last" && (n["cs"] != 2 || n["ap"] != 1))) {print 99; exit}
             t += (2 - n["cs"]) * (6700 * .24 + 240) + (2 - n["ap"]) * (13300 * (ap ? ap : .33) + 240); if (ap && 13300 * ap + 240 > 5400) t = 99 * 3600; printf "%.2f", t / 3600}' <<< "$said")
    say "all ten runs would take $total GPU hours (99: a speed is missing, or an AP would not fit its limit)"; awk -v t=$total 'BEGIN {exit !(t < 11.5)}' || halt "the ten runs do not fit in 11.5 hours"
fi
for x in $RUNS; do
    name=burden-s442-${x,,}; name=${name//_/-} log=stage442_${x,,}.log limit=""
    [[ $x = AP_* ]] && limit="S442_LIMIT=5400 "  # RULES_ADD.md, 1
    grep -qxF "$name" submitted.txt && { say "$name was already sent"; continue; }
    [ "$(wc -l < submitted.txt)" -lt 10 ] || halt "ten runs are the most"
    jobs=$(remote "runai training standard list --project nglazman 2>&1") && grep -q Workload <<< "$jobs" || halt "Run:ai does not answer (login expired?)"
    grep -q "$name " <<< "$jobs" && halt "$name exists already"
    cmd="runai training standard submit $name --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $GPU --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && ${limit}bash $D/stage442/job_train442.sh ${x/_/ } >> $D/adni/logs/$log 2>&1\""
    [ -n "${DRY:-}" ] && { say "DRY, would send: $cmd"; continue; }
    out=$(remote "$cmd" 2>&1) || halt "$name was not taken: $(tail -n 1 <<< "$out" | cut -c1-200)"
    echo "$name" >> submitted.txt; say "sent $name"
done
say "${DRY:+DRY }END"

#!/bin/bash
# Stage 183: waits for burden-s183 (polls every minute) until its log says DONE, shows a traceback or a missing input,
# Run:ai no longer knows the job (deleted: counted as finished), or nothing changes for QUIET minutes (default 90);
# then copies back score.json and the logs, each first checked on the cluster for anything shaped like an ADNI subject
# ID, and writes the rules with the simulation beside them. Stage 158's wait_s158.sh.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=aicheadnode
R=/nfs/home/nglazman/crl-2/multiview-crl/$D
OUT=$D/causal/stage183
LOG=adni/logs/stage183.log
JOB=burden-s183
QUIET=${QUIET:-90}
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
while true; do
    last=$(remote "tail -n 1 $R/$LOG 2> /dev/null")
    errors=$(remote "cat $R/$LOG $R/adni/stage183/logs/export.log $R/adni/stage183/logs/score.log 2> /dev/null \
        | grep -c -E 'stage 183 FAILED|Traceback|^missing|differ|not stage 131|not a --real|shaped like a subject ID|the map is'")
    fresh=$(remote "find $R/$LOG $R/adni/stage183 -type f -mmin -$QUIET 2> /dev/null | head -1")
    phase=$(remote "runai training standard describe $JOB --project nglazman 2>&1 \
        | awk '/^Phase:/{print \$2} /workload not found/{print \"NotFound\"}'")
    echo "$(date +%H:%M) ${phase:-?} ${errors:-0} errors: $(grep -vE '[0-9]{3}_S_[0-9]{3,5}' <<< "${last:0:90}")"
    case "$last" in *" DONE"*) break ;; esac
    [ "${errors:-0}" -gt 0 ] && break
    case "$phase" in Failed|Error|NotFound) break ;; esac
    [ -n "$last" ] && [ -z "$fresh" ] && break
    sleep 60
done
mkdir -p "$OUT/logs"
for f in "adni/stage183/score.json" "$LOG" "adni/stage183/logs/export.log" "adni/stage183/logs/score.log" \
    "adni/stage183/work/export_facts.json"; do
    n=$(remote "grep -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/$f")
    dest=$OUT/
    case "$f" in *.log) dest=$OUT/logs/ ;; esac
    if [ "$n" = 0 ]; then scp -q -o BatchMode=yes "$HOST:$R/$f" "$dest" && echo "copied $f";
    else echo "not copied ($n lines shaped like a subject ID, or missing): $f"; fi
done
remote "tail -n 5 $R/$LOG" | grep -vE '[0-9]{3}_S_[0-9]{3,5}'
if [ -f "$OUT/score.json" ]; then
    PYTHONPATH=$OUT:$D:out/regional_pilot_20261028/shim:. /home/ng24/miniconda3/envs/monai_env/bin/python \
        "$OUT/where_lost.py" rules --adni "$OUT/score.json" --sim "$OUT/sim.json" --summary "$OUT/rules.txt"
fi

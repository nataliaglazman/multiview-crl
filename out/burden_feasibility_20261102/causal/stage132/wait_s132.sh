#!/bin/bash
# Stage 132: waits for burden-s132 (polls every minute) until its log says DONE, shows a traceback or a missing input,
# or nothing changes for QUIET minutes (default 30); then copies back score.json and the job log, each first checked
# on the cluster for anything shaped like an ADNI subject ID, and reads the rules.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=aicheadnode
R=/nfs/home/nglazman/crl-2/multiview-crl/$D
OUT=$D/causal/stage132
LOG=adni/logs/stage132.log
QUIET=${QUIET:-30}
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
while true; do
    last=$(remote "tail -n 1 $R/$LOG 2> /dev/null")
    errors=$(remote "cat $R/$LOG $R/adni/stage132/logs/*.log 2> /dev/null | grep -c -E 'Traceback|^missing'")
    fresh=$(remote "find $R/$LOG $R/adni/stage132 -type f -mmin -$QUIET 2> /dev/null | head -1")
    echo "$(date +%H:%M) ${errors:-0} errors: $(grep -vE '[0-9]{3}_S_[0-9]{3,5}' <<< "${last:0:90}")"
    case "$last" in *" DONE"*) break ;; esac
    [ "${errors:-0}" -gt 0 ] && break
    [ -n "$last" ] && [ -z "$fresh" ] && break
    sleep 60
done
for f in "adni/stage132/score.json" "$LOG"; do
    n=$(remote "grep -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/$f")
    if [ "$n" = 0 ]; then scp -q -o BatchMode=yes "$HOST:$R/$f" "$OUT/" && echo "copied $f";
    else echo "not copied ($n lines shaped like a subject ID, or missing): $f"; fi
done
remote "tail -n 5 $R/$LOG" | grep -vE '[0-9]{3}_S_[0-9]{3,5}'
if [ -f "$OUT/score.json" ]; then
    PYTHONPATH=$OUT:$D/stage90:$D:out/regional_pilot_20261028/shim:. /home/ng24/miniconda3/envs/monai_env/bin/python \
        "$OUT/confounding_wide.py" rules "$OUT/score.json" --stage122 "$D/causal/stage122/out/score.json" \
        --summary "$OUT/rules.txt"
fi

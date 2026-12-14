#!/bin/bash
# Stage 156: waits for burden-s156 (polls every minute) until its log says DONE, shows a traceback or a missing input,
# or nothing changes for QUIET minutes (default 90); then copies back score.json and the two logs, each first checked
# on the cluster for anything shaped like an ADNI subject ID, and writes the rules (with part D-synthetic and parity
# beside them). Stage 154's wait_s154.sh.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=aicheadnode
R=/nfs/home/nglazman/crl-2/multiview-crl/$D
OUT=$D/causal/stage156
LOG=adni/logs/stage156.log
QUIET=${QUIET:-90}
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
while true; do
    last=$(remote "tail -n 1 $R/$LOG 2> /dev/null")
    errors=$(remote "cat $R/$LOG $R/adni/stage156/logs/score.log 2> /dev/null | grep -c -E 'Traceback|^missing'")
    fresh=$(remote "find $R/$LOG $R/adni/stage156 -type f -mmin -$QUIET 2> /dev/null | head -1")
    echo "$(date +%H:%M) ${errors:-0} errors: $(grep -vE '[0-9]{3}_S_[0-9]{3,5}' <<< "${last:0:90}")"
    case "$last" in *" DONE"*) break ;; esac
    [ "${errors:-0}" -gt 0 ] && break
    [ -n "$last" ] && [ -z "$fresh" ] && break
    sleep 60
done
mkdir -p "$OUT/logs"
for f in "adni/stage156/score.json" "$LOG" "adni/stage156/logs/score.log" "adni/stage156/logs/floors.log"; do
    n=$(remote "grep -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/$f")
    dest=$OUT/
    case "$f" in */logs/*.log) dest=$OUT/logs/ ;; esac
    if [ "$n" = 0 ]; then scp -q -o BatchMode=yes "$HOST:$R/$f" "$dest" && echo "copied $f";
    else echo "not copied ($n lines shaped like a subject ID, or missing): $f"; fi
done
remote "tail -n 5 $R/$LOG" | grep -vE '[0-9]{3}_S_[0-9]{3,5}'
if [ -f "$OUT/score.json" ]; then
    PYTHONPATH=$OUT:$D:out/regional_pilot_20261028/shim:. /home/ng24/miniconda3/envs/monai_env/bin/python \
        "$OUT/region_adni.py" rules --adni "$OUT/score.json" --synthetic "$OUT/synthetic/d_synthetic.json" \
        --parity "$OUT/parity" --summary "$OUT/rules.txt"
fi

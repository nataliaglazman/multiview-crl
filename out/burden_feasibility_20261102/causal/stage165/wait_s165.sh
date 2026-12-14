#!/bin/bash
# Stage 165: waits for burden-s165 (polls every minute) until its log says DONE, shows a traceback or a missing input,
# or nothing changes for QUIET minutes (default 300); then copies back readout.json and the two logs, each first checked
# on the cluster for anything shaped like an ADNI subject ID, and writes the rules (with the synthetic reference
# beside them). Stage 158's wait_s158.sh.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=aicheadnode
R=/nfs/home/nglazman/crl-2/multiview-crl/$D
OUT=$D/causal/stage165
LOG=adni/logs/stage165.log
QUIET=${QUIET:-300}
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
while true; do
    last=$(remote "tail -n 1 $R/$LOG 2> /dev/null")
    errors=$(remote "cat $R/$LOG $R/adni/stage165/logs/readout.log 2> /dev/null | grep -c -E 'Traceback|^missing|does not reproduce|cannot be rebuilt|subject ID'")
    fresh=$(remote "find $R/$LOG $R/adni/stage165 -type f -mmin -$QUIET 2> /dev/null | head -1")
    echo "$(date +%H:%M) ${errors:-0} errors: $(grep -vE '[0-9]{3}_S_[0-9]{3,5}' <<< "${last:0:90}")"
    case "$last" in *" DONE"*) break ;; esac
    [ "${errors:-0}" -gt 0 ] && break
    [ -n "$last" ] && [ -z "$fresh" ] && break
    sleep 60
done
mkdir -p "$OUT/logs"
for f in "adni/stage165/readout.json" "$LOG" "adni/stage165/logs/readout.log"; do
    n=$(remote "grep -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/$f")
    dest=$OUT/
    case "$f" in */logs/*.log) dest=$OUT/logs/ ;; esac
    if [ "$n" = 0 ]; then scp -q -o BatchMode=yes "$HOST:$R/$f" "$dest" && echo "copied $f";
    else echo "not copied ($n lines shaped like a subject ID, or missing): $f"; fi
done
remote "tail -n 5 $R/$LOG" | grep -vE '[0-9]{3}_S_[0-9]{3,5}'
if [ -f "$OUT/readout.json" ]; then
    PYTHONPATH=$OUT:$D:out/regional_pilot_20261028/shim:. /home/ng24/miniconda3/envs/monai_env/bin/python \
        "$OUT/crop_readout.py" rules --synthetic "$OUT/synthetic/s165.json" --synthetic-r1 "$OUT/synthetic/s165r.json" \
        --adni "$OUT/readout.json" --summary "$OUT/rules.txt"
fi

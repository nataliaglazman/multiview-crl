#!/bin/bash
# Stage 179's smoke watcher: polls every 5 minutes (up to 24 hours) until the smoke's log ends in SMOKE DONE or fails
# (a traceback, a non-zero exit, or the job Failed); then copies back only the job's log, after checking it holds no
# subject ID, and the GPU memory samples' peak.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage179
HOST=aicheadnode
R=/nfs/home/nglazman/crl-2/multiview-crl/$D
LOG=$R/logs/stage179_smoke.log
mkdir -p "$S/logs"
for poll in $(seq 1 288); do
    state=$(ssh -o BatchMode=yes $HOST "f=$LOG; if [ ! -f \$f ]; then echo waiting; \
        elif grep -q 'SMOKE DONE' \$f; then echo done; \
        elif grep -qE 'Traceback|smoke exit [1-9]|Killed|out of memory' \$f; then echo failed; else echo running; fi; \
        runai training standard list --project nglazman 2>&1 | grep -E '^ *burden-s179-smoke ' | awk '{print \$4}'" 2>&1) \
        || { echo "$(date +%H:%M) the cluster did not answer"; sleep 300; continue; }
    echo "$(date +%H:%M) $(tr '\n' ' ' <<< "$state")"
    grep -qE '^(done|failed)$' <<< "$state" && break
    grep -qE 'Failed|Error' <<< "$state" && break
    sleep 300
done
scp -q -o BatchMode=yes "$HOST:$LOG" "$S/logs/stage179_smoke.log.part" || { echo "no log to copy"; exit 1; }
if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$S/logs/stage179_smoke.log.part"; then
    echo "the smoke log holds a subject ID: not kept on the PC"
    rm -f "$S/logs/stage179_smoke.log.part"
    exit 1
fi
mv "$S/logs/stage179_smoke.log.part" "$S/logs/stage179_smoke.log"
grep -E "^(stage 179|readout|seed|training images|step +[0-9]+ g|PEAK|smoke exit|REAL BLOCKS|.*SMOKE DONE)" \
    "$S/logs/stage179_smoke.log" | cut -c1-240 | grep -v "per block" | tee "$S/smoke_summary.txt"
grep -h "^step" "$S/logs/stage179_smoke.log" | grep -o "[0-9.]*s/step" | tail -1 | sed 's/^/speed /' | tee -a "$S/smoke_summary.txt"

#!/bin/bash
# Stage 296 (rules in causal/stage296/NOTES.md): starts the region arms when the whole-brain read calls for them.
# The user's OK, 21 Dec 16:49: "Chain them" (answering "Start stage 296's region runs tonight if the whole-scan read
# calls for them?"). Run detached; the PID goes to chain.pid and the lines to chain.log.
#   1. waits for `run296.sh train-w score` (PID in run.pid) to end; its log must end with STAGE 296 SCORED;
#   2. reads run/scores.json: every gate passes and R3 is exactly score296.py's TRAIN ("the region arms are to be
#      trained"). Any other reading ends here with its words: reading C (not a test; the weaker spot needs the
#      user's OK), a failed gate, an arm with fewer than ten codes;
#   3. needs 3 GB free on the disk and waits until fewer than three programs hold the GPU;
#   4. runs `run296.sh train-r score` (Rn's ten runs, Rr's ten, the bundles and the read of all four arms).
# Nothing else is started: the one more arm and the weaker spot stay with the user.
# DRY=1 skips the wait and the training and prints the decision; SCORES names another scores.json (for the test).
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage296
PY=$HOME/miniconda3/envs/monai_env/bin/python
SCORES=${SCORES:-$S/run/scores.json}
if [ "${DRY:-0}" != 1 ]; then
    echo $$ > $S/chain.pid
    W=$(cat $S/run.pid)
    while [ -r /proc/$W/cmdline ] && tr '\0' ' ' < /proc/$W/cmdline | grep -q 'run296.sh train-w'; do
        echo "$(date '+%F %T') waiting for the whole-brain runs and their read (PID $W)"; sleep 600
    done
    last=$(tail -1 $S/run.log)
    grep -q 'STAGE 296 SCORED' <<< "$last" || { echo "$(date '+%F %T') STOP: the whole-brain step did not end in a read: $last"; exit 1; }
fi
[ -s "$SCORES" ] || { echo "$(date '+%F %T') STOP: no $SCORES"; exit 1; }
verdict=$("$PY" -I -c "
import json, sys
sys.path.insert(0, '$S')
import score296 as X
r = json.load(open('$SCORES'))
failed = [k for k, g in r['gates'].items() if not g['passes']]
r3 = r['report']['R3']
print('TRAIN' if not failed and r3 == X.TRAIN else 'STOP: ' + ('gates fail: ' + ', '.join(failed) + '; ' if failed else '') + 'R3: ' + r3)
") || { echo "$(date '+%F %T') STOP: the scores could not be read"; exit 1; }
echo "$(date '+%F %T') the whole-brain read: $verdict"
[ "$verdict" = TRAIN ] || exit 0
free=$(df -BG --output=avail $D | tail -1 | tr -dc 0-9)
[ "$free" -ge 3 ] || { echo "$(date '+%F %T') STOP: only $free GB free on the disk"; exit 1; }
[ "${DRY:-0}" = 1 ] && { echo "dry run: the region arms would be trained now ($free GB free)"; exit 0; }
while [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c .)" -ge 3 ]; do
    echo "$(date '+%F %T') waiting: three or more programs hold the GPU"; sleep 300
done
echo "$(date '+%F %T') starting the region arms (run_r.log)"
bash $S/run296.sh train-r score > $S/run_r.log 2>&1
echo "$(date '+%F %T') the region step ended: $(tail -1 $S/run_r.log)"

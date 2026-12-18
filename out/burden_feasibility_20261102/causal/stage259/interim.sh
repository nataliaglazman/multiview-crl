#!/bin/bash
# Stage 259: the rule's own scoring of the blocks finished so far, while the jobs run. Described only: rule R259 is
# read once, at 200,000 steps, by score.sh on all nine blocks (wait.sh starts it); the end at 200,000 steps is never
# scored here. One pass: waits until all ten seeds have finished a block end that is not scored here yet (one ssh call
# every 10 minutes), copies the finished blocks back (wait.sh copy), compares each copied model with the cluster's
# checksum, and scores every such end in one go into causal/stage259/interim (score.sh with ENDS; the reference and
# stage 250's codes are in the same calls, so gate G4 is checked each time). interim/ends.txt holds the ends scored.
#   bash causal/stage259/interim.sh         one pass; ends when the next block end is scored, or the watcher has ended
#   NOW=1 bash causal/stage259/interim.sh   scores what is finished now, or says that nothing new is
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage259
HOST=${HOST:-aicheadnode}
R=${R:-/nfs/home/nglazman/crl-2/multiview-crl/out/burden_feasibility_20261102}
P=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_n20k_abl_codebatch_predict1_c8_20k_a100
OUT=$S/interim
mkdir -p "$OUT"
remote() { ssh -o BatchMode=yes -o ConnectTimeout=30 "$HOST" "$1"; }
# the block ends (thousand steps) that all ten seeds have finished, then "ok"
FINISHED='cd '$R'/logs && for e in 040 060 080 100 120 140 160 180; do
    [ "$(grep -lax DONE '$P'_to${e}k_s*.log 2> /dev/null | wc -l)" = 10 ] && echo $e; done; echo ok'
while true; do
    got=$(remote "$FINISHED" 2> /dev/null)
    if grep -qx ok <<< "$got"; then
        ends=$(grep -vx ok <<< "$got" | tr '\n' ' ' | sed 's/ $//')
        scored=$(cat "$OUT/ends.txt" 2> /dev/null || true)
        if [ -n "$ends" ] && [ "$ends" != "$scored" ]; then break; fi
        if [ "${NOW:-0}" = 1 ]; then
            echo "$(date '+%d %b %H:%M') nothing new: block ends finished by all ten seeds: ${ends:-none}; scored here: ${scored:-none}"
            exit 0
        fi
        if ! kill -0 "$(cat "$S/wait.pid" 2> /dev/null)" 2> /dev/null; then
            echo "$(date '+%d %b %H:%M') the watcher has ended; no further interim scoring (scored here: ${scored:-none})"
            exit 0
        fi
    fi
    sleep "${EVERY:-600}"
done
last=${ends##* }
echo "$(date '+%d %b %H:%M') all ten seeds have finished the blocks to: $ends (thousand steps)"
bash "$S/wait.sh" copy
models=$(for e in $ends; do for s in 6 7 8 9 10 11 12 13 14 15; do printf '%s ' "${P}_to${e}k_s$s/model.pt"; done; done)
there=$(remote "cd $R/runs && sha256sum $models" 2> /dev/null)
here=$(cd "$D/runs" && sha256sum $models 2> /dev/null)
if [ -z "$there" ] || [ "$there" != "$here" ]; then
    echo "a copied model differs from the cluster's, or is missing: not scored"
    diff <(echo "$there") <(echo "$here") | head -6
    exit 1
fi
echo "$(date '+%d %b %H:%M') $(wc -l <<< "$here") models match the cluster's; scoring into $OUT"
if ! ENDS="$ends" OUT="$OUT" bash "$S/score.sh" > "$OUT/score_to${last}k.log" 2>&1; then
    echo "the scoring stopped (see $OUT/score_to${last}k.log):"
    tail -5 "$OUT/score_to${last}k.log"
    exit 1
fi
echo "$ends" > "$OUT/ends.txt"
cp "$OUT/summary.txt" "$OUT/summary_to${last}k.txt"
echo "$(date '+%d %b %H:%M') interim scoring to ${last},000 steps (described only; rule R259 is read at 200,000):"
cat "$OUT/summary.txt"

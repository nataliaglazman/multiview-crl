#!/bin/bash
# Stage 259: the rule's own scoring of the blocks finished so far, while the jobs run. Described only: rule R259 is
# read once, at 200,000 steps, by score.sh on all nine blocks (wait.sh starts it); the end at 200,000 steps is never
# scored here.
# A pass takes the first block end (040 ... 180) that all ten seeds have finished and that is not scored here yet,
# waiting for one if need be (one ssh call every 10 minutes). It copies the finished blocks back (wait.sh copy),
# compares each copied model of that end with the cluster's checksum, and scores that end alone into interim/toEEEk
# (score.sh with ENDS; the reference and stage 250's codes are in every call, so gate G4 is checked each time). Then
# interim_join.py joins the ends scored so far into interim/a.json and detect.json, summary.py reads them into
# interim/summary.txt (gates G1, G2 and G4 over all ends scored), and progress.sh refreshes the trainer's table.
# One end per call keeps a pass at about an hour on the loaded PC (30 codes took 72 minutes on 18 Dec).
#   bash causal/stage259/interim.sh          one pass
#   NOW=1 bash causal/stage259/interim.sh    one pass without waiting, or says that nothing new is finished
#   LOOP=1 bash causal/stage259/interim.sh   pass after pass; ends when the complete or the holding codes differ from
#                                            the block end before, after the end at 180,000 steps, when something
#                                            fails, or when the watcher has ended
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage259
. "$HERE/cluster.env" # HOST, R, SSH_EXTRA, TAGS: where the run is (CREATE since 19 Dec)
P=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_n20k_abl_codebatch_predict1_c8_20k_a100
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
OUT=$S/interim
mkdir -p "$OUT"
# shellcheck disable=SC2086
remote() { ssh -o BatchMode=yes -o ConnectTimeout=30 $SSH_EXTRA "$HOST" "$1"; }
# the block ends (thousand steps) that all ten seeds have finished, then "ok"
FINISHED='cd '$R'/logs && for e in 040 060 080 100 120 140 160 180; do
    [ "$(grep -lax DONE '$P'_to${e}k_s*.log 2> /dev/null | wc -l)" = 10 ] && echo $e; done; echo ok'
while true; do
    while true; do
        got=$(remote "$FINISHED" 2> /dev/null)
        if grep -qx ok <<< "$got"; then
            scored=$(cat "$OUT/ends.txt" 2> /dev/null || true)
            e=""
            for x in $(grep -vx ok <<< "$got"); do
                case " $scored " in *" $x "*) ;; *) e=$x; break ;; esac
            done
            [ -n "$e" ] && break
            if [ "${NOW:-0}" = 1 ]; then
                echo "$(date '+%d %b %H:%M') nothing new: finished by all ten seeds: $(grep -vx ok <<< "$got" | tr '\n' ' '); scored here: ${scored:-none}"
                exit 0
            fi
            if [ "$scored" != "${scored%180}" ]; then echo "$(date '+%d %b %H:%M') the end at 180,000 steps is scored: done"; exit 0; fi
            if ! kill -0 "$(cat "$S/wait.pid" 2> /dev/null)" 2> /dev/null; then
                echo "$(date '+%d %b %H:%M') the watcher has ended; no further interim scoring (scored here: ${scored:-none})"
                exit 0
            fi
        fi
        sleep "${EVERY:-600}"
    done
    echo "$(date '+%d %b %H:%M') all ten seeds have finished the block to ${e},000 steps"
    bash "$S/wait.sh" copy
    models=$(for s in 6 7 8 9 10 11 12 13 14 15; do printf '%s ' "${P}_to${e}k_s$s/model.pt"; done)
    there=$(remote "cd $R/runs && sha256sum $models" 2> /dev/null)
    here=$(cd "$D/runs" && sha256sum $models 2> /dev/null)
    if [ -z "$there" ] || [ "$there" != "$here" ]; then
        echo "a copied model differs from the cluster's, or is missing: not scored"
        diff <(echo "$there") <(echo "$here") | head -6
        exit 1
    fi
    echo "$(date '+%d %b %H:%M') $(wc -l <<< "$here") models match the cluster's; scoring into $OUT/to${e}k"
    if ! ENDS="$e" OUT="$OUT/to${e}k" bash "$S/score.sh" > "$OUT/score_to${e}k.log" 2>&1; then
        echo "the scoring stopped (see $OUT/score_to${e}k.log):"
        tail -5 "$OUT/score_to${e}k.log"
        exit 1
    fi
    # that call's own summary sees one end only (its gates and its restart lines are not those of the chain)
    echo "one end's call; read ../summary.txt, which joins the ends scored so far" > "$OUT/to${e}k/summary.txt"
    echo "note: the summary printed above is of this call alone; read $OUT/summary.txt" >> "$OUT/score_to${e}k.log"
    "$PY" "$S/interim_join.py" "$OUT" || exit 1
    echo "${scored:+$scored }$e" > "$OUT/ends.txt"
    "$PY" "$S/summary.py" "$OUT" > "$OUT/summary.txt"
    cp "$OUT/summary.txt" "$OUT/summary_to${e}k.txt"
    bash "$S/progress.sh" > /dev/null 2>&1 || true
    echo "$(date '+%d %b %H:%M') interim scoring to ${e},000 steps (described only; rule R259 is read at 200,000):"
    cat "$OUT/summary.txt"
    [ "${LOOP:-0}" = 1 ] || exit 0
    if [ "$(cat "$OUT/changed.txt")" = changed ]; then echo "the complete or the holding codes differ from the end before"; exit 0; fi
    if grep -q "^   G[0-9]" "$OUT/summary.txt"; then echo "a gate line is printed above"; exit 0; fi
done

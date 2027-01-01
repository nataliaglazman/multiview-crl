#!/bin/bash
# Stage 311 watcher, started by submit_s311.sh: waits for the CPU job (done, an error, a failed exit, or gone), copies
# back the aggregates (checked for subject IDs; maps.npz once the job has checked it) and reads the rules into rules.txt.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=aicheadnode
R=/nfs/home/nglazman/crl-2/multiview-crl/$D
OUT=$D/causal/stage311
JOB=${JOB:-burden-s311}
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
lost=0
while true; do
    sleep 40
    state=$(remote "tail -n 1 $R/adni/logs/stage311.log 2> /dev/null; echo '|'; tail -n 1 $R/adni/stage311/logs/score.log 2> /dev/null; echo '|'
        cat $R/adni/logs/stage311.log $R/adni/stage311/logs/score.log 2> /dev/null | grep -a -c -E 'Traceback|REFUSED|did not finish|gate I fails'
        echo '|'; runai training standard describe $JOB --project nglazman 2>&1 | awk '/^Phase:/{p=\$2} /workload not found/{p=\"NotFound\"} END{print p}'")
    state=$(tr '\n' ' ' <<< "$state")
    echo "$(date '+%F %H:%M:%S') $(grep -vE '[0-9]{3}_S_[0-9]{3,5}' <<< "${state:0:300}")"
    case "$state" in *"stage 311 DONE"*) break ;; esac
    errors=$(cut -d'|' -f3 <<< "$state" | tr -d ' ')
    [ "${errors:-0}" -gt 0 ] 2> /dev/null && break
    case "$(cut -d'|' -f4 <<< "$state" | tr -d ' ')" in
        Succeeded|Failed|Completed|Error|NotFound) lost=$((lost + 1)); [ "$lost" -ge 3 ] && break ;;
        *) lost=0 ;;
    esac
done
mkdir -p "$OUT/logs"
for f in adni/stage311/score.json adni/logs/stage311.log adni/stage311/logs/score.log adni/stage311/logs/exits.txt; do
    n=$(remote "test -f $R/$f && { grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/$f || true; } || echo missing")
    dest=$OUT/logs/
    case "$f" in *score.json) dest=$OUT/ ;; esac
    if [ "$n" = 0 ]; then scp -q -o BatchMode=yes "$HOST:$R/$f" "$dest" && echo "copied $f"; else echo "not copied ($n): $f"; fi
done
if grep -q "stage 311 DONE" "$OUT/logs/stage311.log" 2> /dev/null && grep -q "all numeric" "$OUT/logs/stage311.log"; then
    scp -q -o BatchMode=yes "$HOST:$R/adni/stage311/maps.npz" "$OUT/maps.npz" && echo "copied adni/stage311/maps.npz"
    PYTHONPATH=$OUT OMP_NUM_THREADS=2 "$PY" "$OUT/score311.py" rules --score "$OUT/score.json" --sim "$OUT/sim_summary.json" --out "$OUT"
else
    echo "the job did not finish: the rules are not read"
fi
echo "$(date '+%F %H:%M') wait_s311.sh done"

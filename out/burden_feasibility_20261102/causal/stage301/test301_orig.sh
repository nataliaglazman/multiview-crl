#!/bin/bash
# Stage 301's gate C for the recipe against the cluster's warm.py (69506dc92387), run again after test301.sh r: that
# trainer reads reference/flags.txt from its own folder, so stage 145's copy cannot run where it lies. A copy goes to
# tests/orig/ beside a link to the study's reference/ folder, trains the recipe command into tests/r/runs/r145b, and is
# compared with stage 267's run r267. Waits for the PID given (test301.sh r) first.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage301
T=$S/tests/r
PY=$HOME/miniconda3/envs/monai_env/bin/python
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:. PYTHONUNBUFFERED=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3
[ -n "${1:-}" ] && while kill -0 "$1" 2> /dev/null; do sleep 30; done
mkdir -p $S/tests/orig
cp $D/causal/stage145/warm_1bf7c96.py $S/tests/orig/warm.py
ln -sfn ../../../../reference $S/tests/orig/reference
[ "$(sha256sum $S/tests/orig/warm.py | cut -c1-12)" = 69506dc92387 ] || { echo "the copy is not 69506dc92387"; exit 1; }
[ -e $S/tests/orig/reference/flags.txt ] || { echo "the link does not reach reference/flags.txt"; exit 1; }
FLAGS=(--pool tail --t1key t1_04 --code-batches 50 --code-neighbours 31 --residual --jitter 2 --rotate 3
       --patch-weight 0 --content-units 8 --contrastive-loss-type infonce --predict-weight 1 --seed 6)
start=$SECONDS
"$PY" $S/tests/orig/warm.py $D/bank_causal_nofield_fixedpos $T/runs/r145b cold 300 100 "${FLAGS[@]}" > $T/logs/r145b.log 2>&1
echo "$(date '+%F %T') r145b: exit $? after $((SECONDS - start)) s, $(tail -1 $T/logs/r145b.log)" | tee -a $S/tests/r.txt
echo "== gate C145 (again, the cluster's warm.py from a folder with reference/): r145b against r267" | tee -a $S/tests/r.txt
"$PY" $S/compare301.py $T/runs/r145b $T/logs/r145b.log $T/runs/r267 $T/logs/r267.log 2>&1 | tee -a $S/tests/r.txt

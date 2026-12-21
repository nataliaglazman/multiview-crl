#!/bin/bash
# Stage 283, on the PC, before any training (rules in causal/stage283/NOTES.md): build one bank (the main bank plus the
# spot at one gain), give it its residual channel, and measure what gates K1-K3 read. Nothing is trained and nothing
# leaves the PC.
#   bash causal/stage283/gates283.sh LETTER GAIN      e.g.  gates283.sh h 1.0
# A bank that is already built (and its residual channel) is not built again: only the measurements are run.
# Outputs: the bank folder, and causal/stage283/gates/LETTER/{build.log,residual.log,effect.json,effect.txt,readable.json}.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage283
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
CPUS=${CPUS:-0-15}
WORKERS=${WORKERS:-6}
RADIUS=0.09  # the spot's full radius (the notes: at 0.1 seven subjects have no room)
[ $# = 2 ] || { echo "usage: gates283.sh LETTER GAIN"; exit 1; }
letter=$1
gain=$2
bank=$D/bank_causal_nofield_fixedpos_s283$letter
out=$S/gates/$letter
mkdir -p "$out"
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:. PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
if grep -qx 'BANK DONE' "$out/build.log" 2> /dev/null && [ -s "$bank/bank283.json" ]; then
    echo "$(date '+%F %T') bank $letter: already built (gain $("$PY" -I -c "import json; print(json.load(open('$bank/bank283.json'))['spot']['gain'])"))"
    [ "$("$PY" -I -c "import json; print(float(json.load(open('$bank/bank283.json'))['spot']['gain']) == float('$gain'))")" = True ] || { echo "FAILED: that bank has another gain"; exit 1; }
else
    echo "$(date '+%F %T') bank $letter: build (gain $gain)"
    taskset -c "$CPUS" "$PY" "$S/build283.py" "$bank" --gain "$gain" --radius "$RADIUS" --workers "$WORKERS" > "$out/build.log" 2>&1
    grep -qx 'BANK DONE' "$out/build.log" || { echo "FAILED: the build (see $out/build.log)"; exit 1; }
fi
if grep -qx 'RESIDUAL DONE' "$out/residual.log" 2> /dev/null && [ -s "$bank/train_flair_res.npy" ]; then
    echo "$(date '+%F %T') bank $letter: residual channel already there"
else
    echo "$(date '+%F %T') bank $letter: residual channel"
    (cd "$D" && BANK_WORKERS=$WORKERS taskset -c "$CPUS" "$PY" residual_bank.py "$(basename "$bank")" t1_04 flair) > "$out/residual.log" 2>&1
    grep -qx 'RESIDUAL DONE' "$out/residual.log" || { echo "FAILED: the residual channel (see $out/residual.log)"; exit 1; }
fi
echo "$(date '+%F %T') bank $letter: image effect of all eight parts (K2)"
taskset -c "$CPUS" "$PY" "$S/size283.py" effect "$out/effect.json" --gain "$gain" --radius "$RADIUS" --subjects 120 --workers "$WORKERS" \
    > "$out/effect.log" 2>&1 || { echo "FAILED: size283.py effect"; exit 1; }
echo "$(date '+%F %T') bank $letter: positive control (K3)"
OMP_NUM_THREADS=$WORKERS MKL_NUM_THREADS=$WORKERS OPENBLAS_NUM_THREADS=$WORKERS taskset -c "$CPUS" "$PY" "$S/readable283.py" \
    "$bank" "$out/readable.json" --t1key t1_04 --threads "$WORKERS" > "$out/readable.log" 2>&1 || { echo "FAILED: readable283.py"; exit 1; }
echo "$(date '+%F %T') bank $letter: measured"

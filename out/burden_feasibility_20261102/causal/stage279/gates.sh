#!/bin/bash
# Stage 279, on the PC, before any training (rules in causal/stage279/NOTES.md, amendment A1): build one bank (the main
# bank with one part's amplitude lowered), give it its residual channel, and measure what gates B1-B3 read. Nothing is
# trained and nothing leaves the PC.
#   bash causal/stage279/gates.sh LETTER --amp NAME=SCALE      e.g.  gates.sh s1 --amp sulcal=0.05
# Outputs: the bank folder, and causal/stage279/gates/LETTER/{build.log,residual.log,effect.json,effect.txt,readable.json}.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage279
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
CPUS=${CPUS:-0-15}
WORKERS=${WORKERS:-6}
letter=$1
[ "${2:-}" = --amp ] && [ $# = 3 ] || { echo "usage: gates.sh LETTER --amp NAME=SCALE"; exit 1; }
amp=$3
bank=$D/bank_causal_nofield_fixedpos_s279$letter
out=$S/gates/$letter
mkdir -p "$out"
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:. PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
echo "$(date '+%F %T') bank $letter: build (--amp $amp)"
taskset -c "$CPUS" "$PY" "$S/build279.py" "$bank" --workers "$WORKERS" --amp "$amp" > "$out/build.log" 2>&1
grep -qx 'BANK DONE' "$out/build.log" || { echo "FAILED: the build (see $out/build.log)"; exit 1; }
echo "$(date '+%F %T') bank $letter: residual channel"
(cd "$D" && BANK_WORKERS=$WORKERS taskset -c "$CPUS" "$PY" residual_bank.py "$(basename "$bank")" t1_04 flair) > "$out/residual.log" 2>&1
grep -qx 'RESIDUAL DONE' "$out/residual.log" || { echo "FAILED: the residual channel (see $out/residual.log)"; exit 1; }
echo "$(date '+%F %T') bank $letter: image effect of all seven parts (B2)"
taskset -c "$CPUS" "$PY" "$D/causal/stage278/effect.py" "$out/effect.json" --subjects 120 --workers "$WORKERS" \
    --amp "$amp" > "$out/effect.log" 2>&1 || { echo "FAILED: effect.py"; exit 1; }
echo "$(date '+%F %T') bank $letter: positive control (B3)"
OMP_NUM_THREADS=$WORKERS MKL_NUM_THREADS=$WORKERS OPENBLAS_NUM_THREADS=$WORKERS taskset -c "$CPUS" "$PY" "$S/readable.py" \
    "$bank" "$out/readable.json" --t1key t1_04 --threads "$WORKERS" > "$out/readable.log" 2>&1 || { echo "FAILED: readable.py"; exit 1; }
echo "$(date '+%F %T') bank $letter: measured"

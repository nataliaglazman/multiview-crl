#!/bin/bash
# Stage 295, on the PC, before any training (rules in causal/stage295/NOTES.md): gate B0's test, then for each bank
# (a10, a20, a40: the main bank with sulcal's amplitude at x 0.1, x 0.2, x 0.4) the build by stage 279's build279.py
# unchanged, its residual channel, and what gates B1-B3 read (stage 278's effect.py, stage 279's readable.py), as
# stage 279's gates.sh did for its banks. Nothing is trained and nothing leaves the PC. A bank whose readable.json
# exists is skipped.
#   bash causal/stage295/gates295.sh [a10 a20 a40]
# From 22 Dec also a63, the one more dose the rules place (the geometric mean of x 0.4 and x 1): gates295.sh a63
# Outputs: the bank folders, causal/stage295/gates/b0.log and gates/LETTER/{build.log,residual.log,effect.json,readable.json}.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage295
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
CPUS=${CPUS:-0-15}
WORKERS=${WORKERS:-6}
echo $$ > $S/gates.pid
mkdir -p $S/gates
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:. PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
dose() { case $1 in a10) echo 0.1 ;; a20) echo 0.2 ;; a40) echo 0.4 ;; a63) echo 0.6324555320336759 ;; *) echo "unknown bank $1" >&2; exit 1 ;; esac; }
letters=("$@"); [ ${#letters[@]} -gt 0 ] || letters=(a10 a20 a40)
# B0: the builder is the committed file, and its test passes again (beside the first build; one CPU, about 5 minutes)
if git diff --quiet HEAD -- $D/causal/stage279/build279.py && git ls-files --error-unmatch $D/causal/stage279/build279.py > /dev/null 2>&1; then
    echo "build279.py is the committed file ($(sha256sum $D/causal/stage279/build279.py | cut -c1-12))" > $S/gates/b0.log
else
    echo "FAILED: build279.py differs from the committed file"; exit 1
fi
(cd $D && taskset -c "$CPUS" "$PY" -m unittest causal/stage279/test_build279.py) >> $S/gates/b0.log 2>&1 &
test_pid=$!
for letter in "${letters[@]}"; do
    amp="sulcal=$(dose $letter)" || exit 1
    bank=$D/bank_causal_nofield_fixedpos_s295$letter
    out=$S/gates/$letter
    if [ -s $out/readable.json ]; then echo "$(date '+%F %T') bank $letter: already measured"; continue; fi
    [ ! -e $bank ] || { echo "FAILED: $bank exists but is not measured"; exit 1; }
    mkdir -p "$out"
    echo "$(date '+%F %T') bank $letter: build (--amp $amp)"
    taskset -c "$CPUS" "$PY" "$D/causal/stage279/build279.py" "$bank" --workers "$WORKERS" --amp "$amp" > "$out/build.log" 2>&1
    grep -qx 'BANK DONE' "$out/build.log" || { echo "FAILED: the build (see $out/build.log)"; exit 1; }
    echo "$(date '+%F %T') bank $letter: residual channel"
    (cd "$D" && BANK_WORKERS=$WORKERS taskset -c "$CPUS" "$PY" residual_bank.py "$(basename "$bank")" t1_04 flair) > "$out/residual.log" 2>&1
    grep -qx 'RESIDUAL DONE' "$out/residual.log" || { echo "FAILED: the residual channel (see $out/residual.log)"; exit 1; }
    echo "$(date '+%F %T') bank $letter: image effect of all seven parts (B2)"
    taskset -c "$CPUS" "$PY" "$D/causal/stage278/effect.py" "$out/effect.json" --subjects 120 --workers "$WORKERS" \
        --amp "$amp" > "$out/effect.log" 2>&1 || { echo "FAILED: effect.py"; exit 1; }
    echo "$(date '+%F %T') bank $letter: positive control (B3)"
    OMP_NUM_THREADS=$WORKERS MKL_NUM_THREADS=$WORKERS OPENBLAS_NUM_THREADS=$WORKERS taskset -c "$CPUS" "$PY" \
        "$D/causal/stage279/readable.py" "$bank" "$out/readable.json" --t1key t1_04 --threads "$WORKERS" > "$out/readable.log" 2>&1 \
        || { echo "FAILED: readable.py"; exit 1; }
    echo "$(date '+%F %T') bank $letter: measured"
done
wait $test_pid; echo "$(date '+%F %T') B0's test ended with exit $? (gates/b0.log)"
echo "$(date '+%F %T') GATES MEASURED"

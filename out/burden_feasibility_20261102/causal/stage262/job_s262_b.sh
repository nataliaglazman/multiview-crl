#!/bin/bash
# Stage 262, check B (post hoc; definitions in causal/stage262/NOTES.md "Check B", written 18 Dec 17:29): one CPU job.
# Reads stage 244's 15 codes, E512's codes, stage 244's score and the bank's images; writes adni/stage262/bank.json
# (aggregates only).
#   bash out/burden_feasibility_20261102/stage262/job_s262_b.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage262
PS=$D/stage262:$D/stage244:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONWARNINGS=ignore
echo "$(date '+%F %T') stage 262 check B on $(hostname)"
PYTHONPATH=$PS python -c "import bank262, dupcheck262, score262, score244
assert bank262.__file__.endswith('/stage262/bank262.py'), bank262.__file__
assert score262.__file__.endswith('/stage262/score262.py'), score262.__file__
assert score244.__file__.endswith('/stage244/score244.py') and score244.AP.__file__.endswith('/stage107/adni_purepy.py')
assert dupcheck262.__file__.endswith('/stage262/dupcheck262.py'), dupcheck262.__file__
print('bank262.py, dupcheck262.py and score262.py from stage262, stage 244 score244.py, stage 107 adni_purepy.py')"
mkdir -p "$O/logs"
PYTHONPATH=$PS python "$D/stage262/bank262.py" check "$O/bank.json" --adni "$A" > "$O/logs/bank.log" 2>&1 \
    || { echo "check B did not finish:"; tail -n 3 "$O/logs/bank.log" | cut -c1-200; exit 1; }
grep -E '^(c[0-9]|E512|pairs|images|CHECK B)' "$O/logs/bank.log" | cut -c1-240 || true
for f in "$O/bank.json" "$O/logs/bank.log"; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then echo "$f holds a subject ID"; exit 1; fi
done
grep -q '^CHECK B' "$O/logs/bank.log" || { echo "check B did not finish"; exit 1; }
echo "$(date '+%F %T') stage 262 check B DONE"

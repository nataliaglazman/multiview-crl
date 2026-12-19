#!/bin/bash
# Stage 262, check O (post hoc; definitions in causal/stage262/NOTES.md "Check O", written 18 Dec 17:15): one CPU job.
# Reads stage 262's codes, the bank's IDs and the extra manifest; writes adni/stage262/overlap.json (counts only).
#   bash out/burden_feasibility_20261102/stage262/job_s262_o.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage262
PS=$D/stage262:$D/stage244:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONWARNINGS=ignore
echo "$(date '+%F %T') stage 262 check O on $(hostname)"
PYTHONPATH=$PS python -c "import overlap262, dupcheck262, score262, score244
assert overlap262.__file__.endswith('/stage262/overlap262.py'), overlap262.__file__
assert score262.__file__.endswith('/stage262/score262.py'), score262.__file__
assert score244.__file__.endswith('/stage244/score244.py') and score244.AP.__file__.endswith('/stage107/adni_purepy.py')
assert dupcheck262.__file__.endswith('/stage262/dupcheck262.py'), dupcheck262.__file__
print('overlap262.py, dupcheck262.py and score262.py from stage262, stage 244 score244.py, stage 107 adni_purepy.py')"
mkdir -p "$O/logs"
PYTHONPATH=$PS python "$D/stage262/overlap262.py" check "$O/overlap.json" --adni "$A" > "$O/logs/overlap.log" 2>&1 \
    || { echo "check O did not finish:"; tail -n 3 "$O/logs/overlap.log" | cut -c1-200; exit 1; }
grep -E '^(O1|seed|O3|CHECK O)' "$O/logs/overlap.log" | cut -c1-240 || true
for f in "$O/overlap.json" "$O/logs/overlap.log"; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then echo "$f holds a subject ID"; exit 1; fi
done
grep -q '^CHECK O' "$O/logs/overlap.log" || { echo "check O did not finish"; exit 1; }
echo "$(date '+%F %T') stage 262 check O DONE"

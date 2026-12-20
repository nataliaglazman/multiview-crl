#!/bin/bash
# Stage 273, check P (post hoc; definitions in causal/stage273/NOTES.md "Check P", written 20 Dec 10:44): one CPU job.
# Finds stage 262 check B's near-twin pairs in E512's codes (adni/stage262/codes), reads stage 273's six sides' exports
# and writes adni/stage273/pairs.json (aggregates only); refuses if a file it wrote holds a subject ID. A failure exits
# 0 after its error line, so that Run:ai does not retry it over the log (the watcher reads the line).
#   bash out/burden_feasibility_20261102/stage273/job_s273_pairs.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage273
PS=$D/stage273:$D/stage260:$D/stage222:$D/stage262:$D/stage244:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONWARNINGS=ignore
echo "$(date '+%F %T') stage 273 check P on $(hostname)"
PYTHONPATH=$PS python -c "import pairs273, score273, seeds260, memorisation, seed_stability, bank262, dupcheck262, score262, score244
for m, d in ((pairs273, 'stage273'), (score273, 'stage273'), (seeds260, 'stage260'), (memorisation, 'stage222'),
             (seed_stability, 'stage222'), (bank262, 'stage262'), (dupcheck262, 'stage262'), (score262, 'stage262'),
             (score244, 'stage244')):
    assert m.__file__.endswith('/' + d + '/' + m.__name__ + '.py'), m.__file__
assert score244.AP.__file__.endswith('/stage107/adni_purepy.py'), score244.AP.__file__
print('pairs273 and score273 from stage273, seeds260 from stage260, memorisation and seed_stability from stage222, '
      'bank262, dupcheck262 and score262 from stage262, score244 from stage244, adni_purepy from stage107')"
mkdir -p "$O/logs"
if ! PYTHONPATH=$PS python "$D/stage273/pairs273.py" check "$O/pairs.json" --adni "$A" > "$O/logs/pairs.log" 2>&1; then
    echo "check P did not finish:"; tail -n 3 "$O/logs/pairs.log" | cut -c1-200; exit 0
fi
grep -E '^(pairs|check B|removing|check P|CHECK P)' "$O/logs/pairs.log" | cut -c1-240 || true
for f in "$O/pairs.json" "$O/logs/pairs.log"; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then echo "$f holds a subject ID"; rm -f "$O/pairs.json"; exit 0; fi
done
grep -q '^CHECK P' "$O/logs/pairs.log" || { echo "check P did not finish"; exit 0; }
echo "$(date '+%F %T') stage 273 check P DONE"

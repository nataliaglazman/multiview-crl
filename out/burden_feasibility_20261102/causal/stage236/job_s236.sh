#!/bin/bash
# Stage 236 scoring (rules in causal/stage236/NOTES.md, written 16 Dec before any result): the 2 mm 20-unit arms of
# stages 201-228 re-read on the 431 new subjects with stage 219's split. No training. One CPU job, inside Run:ai:
#   bash out/burden_feasibility_20261102/stage236/job_s236.sh [TAG]
# Writes adni/stage236/score[_TAG].json (aggregates only; TAG names a later run, e.g. s228 once stage 228's arms are
# exported). Logs are appended, so a retried pod leaves its traceback. Refuses if a file it wrote holds a subject ID.
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage236
SUF=${1:+_$1}
export PYTHONPATH=$D/stage236:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 PYTHONWARNINGS=ignore
mkdir -p "$O/logs"
echo "$(date '+%F %T') stage 236 scoring$SUF on $(hostname)"
python -c "import rescore236, recon_check, batches, seed_stability, memorisation
for m in (rescore236, recon_check, batches, seed_stability, memorisation):
    assert m.__file__.endswith('/stage236/' + m.__name__ + '.py'), m.__file__
print('rescore236.py and the stage 184/188/189/219 modules from stage236')"
echo "=== attempt $(date '+%F %T') on $(hostname)" >> "$O/logs/score$SUF.log"
python "$D/stage236/rescore236.py" score "$O/score$SUF.json" --adni "$A" >> "$O/logs/score$SUF.log" 2>&1
grep -E '^(loaded|pooled|new subjects|SCORE)' "$O/logs/score$SUF.log" | tail -n 4 | cut -c1-200 || true
for f in "$O/score$SUF.json" "$O/logs/score$SUF.log"; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then echo "$f holds a subject ID"; exit 1; fi
done
tail -n 1 "$O/logs/score$SUF.log" | grep -q '^SCORE' || { echo "stage 236 scoring did not finish"; exit 1; }
echo "$(date '+%F %T') stage 236 scoring$SUF DONE"

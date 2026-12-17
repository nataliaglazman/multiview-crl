#!/bin/bash
# Stage 233 scoring (rules in causal/stage233/NOTES.md): one CPU job, score233.py score over H and H10 (this stage), CV
# (stage 220), CV10 (this stage's export of CV's step-10,000 checkpoints) and C (stage 131), on the new subjects with
# stage 219's split; memorisation, anatomy and the half's make-up described. Run inside Run:ai:
#   bash out/burden_feasibility_20261102/stage233/job_s233_score.sh
# Writes adni/stage233/score.json and finals.txt (aggregates only); refuses if any file it wrote holds a subject ID.
# Stage 228's job_s228_score.sh, adapted.
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage233
export PYTHONPATH=$D/stage233:$D/stage187:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 THREADS=16
export PYTHONWARNINGS=ignore
mkdir -p "$O/logs"
echo "$(date '+%F %T') stage 233 scoring on $(hostname)"
python -c "import score233, batches, memorisation, seed_stability, recon_check, retrain, width, adni_anchors, own_parts, shared_measures, code_to_code
for m in (score233, batches, memorisation, seed_stability, recon_check):
    assert m.__file__.endswith('/stage233/' + m.__name__ + '.py'), m.__file__
for m in (retrain, width, adni_anchors, own_parts, shared_measures, code_to_code):
    assert m.__file__.endswith('/stage187/' + m.__name__ + '.py'), m.__file__
print('score233.py and its modules from stage233; the readout from stage187')"
: > "$O/finals.txt"
# H and CV: the step 50, 10,000 and 20,000 lines (gate L reads H's first and last training InfoNCE) and H's line naming
# its training rows (gate S); C: the step-20,000 lines (described).
for run in adni_n4_96_codebatch_predict1_c20_20k_j3_{half_,v100_}s{42,1,2}; do
    if [ -f "$A/logs/$run.log" ]; then
        { grep -E '^step +(50|10000|20000) |^training rows: ' "$A/logs/$run.log" | grep -v rebuilt || true; } \
            | cut -c1-240 | sed "s/^/$run: /" >> "$O/finals.txt"
    fi
done
for run in adni_n4_96_codebatch_predict1_c20_20k_j3_s{42,1,2}; do
    if [ -f "$A/logs/$run.log" ]; then
        { grep -E '^step +20000 ' "$A/logs/$run.log" || true; } | cut -c1-200 | sed "s/^/$run: /" >> "$O/finals.txt"
    fi
done
python "$D/stage233/score233.py" score "$O/score.json" --adni "$A" --half "$O/half_rows.npy" \
    --bank2 "$A/bank_n4_96" --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
    --manifest "$A/bank_n4_64/manifest.csv" > "$O/logs/score.log" 2>&1
grep -E '^(loaded|new subjects|anatomy|SCORE)' "$O/logs/score.log" | cut -c1-200 || true
for f in "$O/score.json" "$O/finals.txt" "$O"/logs/*.log; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then echo "$f holds a subject ID"; exit 1; fi
done
grep -q '^SCORE' "$O/logs/score.log" || { echo "stage 233 scoring did not finish"; exit 1; }
echo "$(date '+%F %T') stage 233 scoring DONE"

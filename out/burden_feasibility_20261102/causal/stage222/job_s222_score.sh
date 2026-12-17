#!/bin/bash
# Stage 222 scoring (rules in causal/stage222/NOTES.md): one CPU job, remedies222.py score over C (stage 131), CV (stage
# 220, if exported), A and E (this stage, and their step-10,000 checkpoints) and ae20 (stage 157). Run inside Run:ai:
#   bash out/burden_feasibility_20261102/stage222/job_s222_score.sh
# Writes adni/stage222/score.json and finals.txt (aggregates only); refuses if any file it wrote holds a subject ID.
# Stage 220's job_s220_score.sh, adapted.
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage222
export PYTHONPATH=$D/stage222:$D/stage187:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 THREADS=16
export PYTHONWARNINGS=ignore
mkdir -p "$O/logs"
echo "$(date '+%F %T') stage 222 scoring on $(hostname)"
python -c "import remedies222, batches, memorisation, seed_stability, retrain, width, adni_anchors, own_parts, shared_measures
for m in (remedies222, batches, memorisation, seed_stability):
    assert m.__file__.endswith('/stage222/' + m.__name__ + '.py'), m.__file__
for m in (retrain, width, adni_anchors, own_parts, shared_measures):
    assert m.__file__.endswith('/stage187/' + m.__name__ + '.py'), m.__file__
print('remedies222.py and its modules from stage222; the readout from stage187')"
: > "$O/finals.txt"
# A and E: the step 0, 50, 10,000 and 20,000 lines (gate L reads A's first and last held-out reconstruction loss and
# E's first and last training InfoNCE); C and CV: the step-20,000 lines (described).
for run in adni_n4_96_codebatch_predict0_c20_20k_j3_{recononly,aeenc}_s{42,1,2}; do
    if [ -f "$A/logs/$run.log" ]; then
        { grep -E '^step +(0|50|10000|20000) ' "$A/logs/$run.log" | grep -v rebuilt || true; } | cut -c1-200 \
            | sed "s/^/$run: /" >> "$O/finals.txt"
    fi
done
for run in adni_n4_96_codebatch_predict1_c20_20k_j3_{,v100_}s{42,1,2}; do
    if [ -f "$A/logs/$run.log" ]; then
        { grep -E '^step +20000 ' "$A/logs/$run.log" || true; } | cut -c1-200 | sed "s/^/$run: /" >> "$O/finals.txt"
    fi
done
# ae20's best validation loss per view (described beside A's held-out reconstruction loss)
python - "$A" >> "$O/finals.txt" <<'EOF'
import json
import sys
from pathlib import Path

for seed in (42, 1, 2):
    path = Path(sys.argv[1]) / "stage157" / f"ae96_u20_s{seed}" / "training.json"
    if path.exists():
        views = json.loads(path.read_text())["views"]
        print(f"ae96_u20_s{seed}: validation t1 {views['t1']['validation_loss']:.5f} "
              f"flair {views['flair']['validation_loss']:.5f}")
EOF
python "$D/stage222/remedies222.py" score "$O/score.json" --adni "$A" --bank2 "$A/bank_n4_96" \
    --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
    --manifest "$A/bank_n4_64/manifest.csv" > "$O/logs/score.log" 2>&1
grep -E '^(loaded|cell|anatomy|SCORE)' "$O/logs/score.log" | cut -c1-200 || true
for f in "$O/score.json" "$O/finals.txt" "$O"/logs/*.log; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then echo "$f holds a subject ID"; exit 1; fi
done
grep -q '^SCORE' "$O/logs/score.log" || { echo "stage 222 scoring did not finish"; exit 1; }
echo "$(date '+%F %T') stage 222 scoring DONE"

#!/bin/bash
# Stage 228 scoring (rules in causal/stage228/NOTES.md): one CPU job, remedies228.py score over C (stage 131), CV (stage
# 220), A and E (stage 228), ae20 (stage 157) and P, PJ and PQ (this stage, with their step-10,000 and best-held-out
# checkpoints). Run inside Run:ai:
#   bash out/burden_feasibility_20261102/stage228/job_s228_score.sh
# Writes adni/stage228/score.json and finals.txt (aggregates only); refuses if any file it wrote holds a subject ID.
# Stage 222's job_s222_score.sh, adapted.
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage228
export PYTHONPATH=$D/stage228:$D/stage187:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 THREADS=16
export PYTHONWARNINGS=ignore
mkdir -p "$O/logs"
echo "$(date '+%F %T') stage 228 scoring on $(hostname)"
python -c "import remedies228, batches, memorisation, seed_stability, retrain, width, adni_anchors, own_parts, shared_measures
for m in (remedies228, batches, memorisation, seed_stability):
    assert m.__file__.endswith('/stage228/' + m.__name__ + '.py'), m.__file__
for m in (retrain, width, adni_anchors, own_parts, shared_measures):
    assert m.__file__.endswith('/stage187/' + m.__name__ + '.py'), m.__file__
print('remedies228.py and its modules from stage228; the readout from stage187')"
: > "$O/finals.txt"
# P, PJ and PQ: the step 0, 50, 10,000 and 20,000 lines (gate L reads each run's first and last training
# reconstruction loss) and the step of its best held-out checkpoint; C and CV: the step-20,000 lines (described).
for arm in P PJ PQ; do
    case "$arm" in P) TAG=j3_aerecon ;; PJ) TAG=j0_aerecon ;; PQ) TAG=j3_nores_aerecon ;; esac
    for s in 42 1 2; do
        run=adni_n4_96_codebatch_predict0_c20_20k_${TAG}_s$s
        if [ -f "$A/logs/$run.log" ]; then
            { grep -E '^step +(0|50|10000|20000) ' "$A/logs/$run.log" | grep -v rebuilt || true; } | cut -c1-200 \
                | sed "s/^/$run: /" >> "$O/finals.txt"
        fi
        if [ -f "$O/logs/best_${arm}_s$s.txt" ]; then sed "s/^/$run: /" "$O/logs/best_${arm}_s$s.txt" >> "$O/finals.txt"; fi
    done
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
python "$D/stage228/remedies228.py" score "$O/score.json" --adni "$A" --bank2 "$A/bank_n4_96" \
    --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
    --manifest "$A/bank_n4_64/manifest.csv" > "$O/logs/score.log" 2>&1
grep -E '^(loaded|cell|anatomy|SCORE)' "$O/logs/score.log" | cut -c1-200 || true
for f in "$O/score.json" "$O/finals.txt" "$O"/logs/*.log; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then echo "$f holds a subject ID"; exit 1; fi
done
grep -q '^SCORE' "$O/logs/score.log" || { echo "stage 228 scoring did not finish"; exit 1; }
echo "$(date '+%F %T') stage 228 scoring DONE"

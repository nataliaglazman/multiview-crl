#!/bin/bash
# Stage 251 scoring (rules in causal/stage251/NOTES.md): one CPU job, score251.py score over c512 (stage 150), ae512
# (stage 175) and E512, P512 (this stage, with their step-10,000 exports, P512's best held-out checkpoint and the
# untrained twins). Run inside Run:ai:
#   bash out/burden_feasibility_20261102/stage251/job_s251_score.sh
# Writes adni/stage251/score.json and finals.txt (aggregates only); refuses if any file it wrote holds a subject ID.
# Stage 228's job_s228_score.sh, adapted.
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage251
export PYTHONPATH=$D/stage251:$D/stage187:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 THREADS=16
export PYTHONWARNINGS=ignore
mkdir -p "$O/logs"
echo "$(date '+%F %T') stage 251 scoring on $(hostname)"
python -c "import score251, retrain, width, adni_anchors, own_parts, shared_measures, code_to_code
assert score251.__file__.endswith('/stage251/score251.py'), score251.__file__
for m in (retrain, width, adni_anchors, own_parts, shared_measures, code_to_code):
    assert m.__file__.endswith('/stage187/' + m.__name__ + '.py'), m.__file__
print('score251.py from stage251; the readout from stage187')"
: > "$O/finals.txt"
# E512 and P512: each job's GPU, the step 0, 50, 10,000 and 20,000 lines (gate L reads each run's first and last training
# loss) and P512's best held-out step; c512: the step-20,000 lines (described).
for arm in E P; do
    case "$arm" in E) TAG=aeenc ;; P) TAG=aerecon ;; esac
    for s in 42 1 2; do
        run=adni_n4_96_codebatch_predict0_c512_20k_j3_${TAG}_s$s
        if [ -f "$A/logs/stage251_${arm}_s$s.log" ]; then
            { grep -E '^gpu ' "$A/logs/stage251_${arm}_s$s.log" | tail -n 1 || true; } | cut -c1-120 \
                | sed "s/^/$run: /" >> "$O/finals.txt"
        fi
        if [ -f "$A/logs/$run.log" ]; then
            { grep -E '^step +(0|50|10000|20000) ' "$A/logs/$run.log" | grep -v rebuilt || true; } | cut -c1-200 \
                | sed "s/^/$run: /" >> "$O/finals.txt"
        fi
        if [ -f "$O/logs/best_${arm}_s$s.txt" ]; then sed "s/^/$run: /" "$O/logs/best_${arm}_s$s.txt" >> "$O/finals.txt"; fi
    done
done
for s in 42 1 2; do
    run=adni_n4_96_codebatch_predict1_c512_20k_j3_s$s
    if [ -f "$A/logs/$run.log" ]; then
        { grep -E '^step +20000 ' "$A/logs/$run.log" || true; } | cut -c1-200 | sed "s/^/$run: /" >> "$O/finals.txt"
    fi
done
# ae512's best validation loss per view (described beside P512's held-out reconstruction)
python - "$A" >> "$O/finals.txt" <<'EOF'
import json
import sys
from pathlib import Path

for seed in (42, 1, 2):
    path = Path(sys.argv[1]) / "stage175" / f"ae96_u512_s{seed}" / "training.json"
    if path.exists():
        views = json.loads(path.read_text())["views"]
        print(f"ae96_u512_s{seed}: validation t1 {views['t1']['validation_loss']:.5f} "
              f"flair {views['flair']['validation_loss']:.5f}")
EOF
python "$D/stage251/score251.py" score "$O/score.json" --adni "$A" --bank2 "$A/bank_n4_96" \
    --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
    --manifest "$A/bank_n4_64/manifest.csv" > "$O/logs/score.log" 2>&1
grep -E '^(loaded|anatomy|SCORE)' "$O/logs/score.log" | cut -c1-200 || true
for f in "$O/score.json" "$O/finals.txt" "$O"/logs/*.log; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then echo "$f holds a subject ID"; exit 1; fi
done
grep -q '^SCORE' "$O/logs/score.log" || { echo "stage 251 scoring did not finish"; exit 1; }
echo "$(date '+%F %T') stage 251 scoring DONE"

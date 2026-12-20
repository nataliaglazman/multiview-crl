#!/bin/bash
# Stage 276 scoring (rules in causal/stage276/NOTES.md): one CPU job. score276.py score reads the 2 mm group (R, stage
# 267's scan-only E512, its step-20,000 exports; A2 at 20k and 48k) and the 1 mm group (R1 at 20k; A1 at 20k and 48k)
# from this stage's exports. Run inside Run:ai:
#   bash out/burden_feasibility_20261102/stage276/job_s276_score.sh
# Writes adni/stage276/score.json and finals.txt (aggregates only); refuses if any file it wrote holds a subject ID.
# Stage 274's job_s274_score.sh, adapted.
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage276
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 THREADS=16
export PYTHONWARNINGS=ignore
mkdir -p "$O/logs"
echo "$(date '+%F %T') stage 276 scoring on $(hostname)"
# The measures: stage 260 S's seeds260.py with stage 222's memorisation.py and seed_stability.py; stage 251's
# score251.py with stage 187's readout. This stage's folder comes after the root so that every other import resolves as
# in stages 251, 260, 267 and 274.
SCORE_PATH=$D/stage260:$D/stage222:$D/stage251:$D/stage187:$D/stage90:$D:$D/stage276:out/regional_pilot_20261028/shim:.
PYTHONPATH=$SCORE_PATH python -c "import score276, seeds260, memorisation, seed_stability, score251
import retrain, width, adni_anchors, own_parts, shared_measures, code_to_code
assert score276.__file__.endswith('/stage276/score276.py'), score276.__file__
assert seeds260.__file__.endswith('/stage260/seeds260.py'), seeds260.__file__
for m in (memorisation, seed_stability):
    assert m.__file__.endswith('/stage222/' + m.__name__ + '.py'), m.__file__
assert score251.__file__.endswith('/stage251/score251.py'), score251.__file__
for m in (retrain, width, adni_anchors, own_parts, shared_measures, code_to_code):
    assert m.__file__.endswith('/stage187/' + m.__name__ + '.py'), m.__file__
print('score276 from stage276; seeds260 from stage260; memorisation and seed_stability from stage222; score251 from '
      'stage251; the readout from stage187')"
: > "$O/finals.txt"
# Copy only the lines the rules read (gates L and E, the GPU, resumes), never individual scans or IDs.
finals() { # JOBLOG RUNLOG RUN
    { grep -aE '^gpu ' "$1" | tail -1 || true
      grep -aE '^extra bank: |^fifth convolution|^input: |^resumed after step|^step +(0|50|[0-9]*000) ' "$2" \
          | grep -av rebuilt || true
    } | cut -c1-240 | sed "s/^/$3: /" >> "$O/finals.txt"
}
for s in 42 1 2; do
    run=adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_s$s
    finals "$A/logs/stage267_R_s$s.log" "$A/logs/$run.log" "$run"
done
for arm in A2 R1 A1; do
    case "$arm" in
        A2) base=adni_n4_96_codebatch_predict0_c512_48k_j3_aeenc_scanonly_amigo ;;
        R1) base=adni_n4_192_codebatch_predict0_c512_20k_j3_aeenc5_scanonly ;;
        A1) base=adni_n4_192_codebatch_predict0_c512_48k_j3_aeenc5_scanonly_amigo ;;
    esac
    for s in 42 1 2; do
        if [ ! -f "$O/DONE_${arm}_s$s" ]; then continue; fi
        finals "$A/logs/stage276_${arm}_s$s.log" "$A/logs/${base}_s$s.log" "${base}_s$s"
    done
done
PYTHONPATH=$SCORE_PATH python "$D/stage276/score276.py" score "$O/score.json" --adni "$A" --bank2 "$A/bank_n4_96" \
    --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
    --manifest "$A/bank_n4_64/manifest.csv" > "$O/logs/score.log" 2>&1
grep -E '^(2mm|1mm|memorisation|anatomy|SCORE)' "$O/logs/score.log" | cut -c1-200 || true
for f in "$O/score.json" "$O/finals.txt" "$O"/logs/*.log; do
    if [ -f "$f" ] && grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then echo "$f holds a subject ID"; exit 1; fi
done
grep -q '^SCORE' "$O/logs/score.log" || { echo "stage 276 scoring did not finish"; exit 1; }
echo "$(date '+%F %T') stage 276 scoring DONE"

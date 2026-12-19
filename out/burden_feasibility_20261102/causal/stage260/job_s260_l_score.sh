#!/bin/bash
# Stage 260 parts L and W, the scoring (rules and amendments A1, A2 in causal/stage260/NOTES.md, written 18 Dec before
# any part L or W result): one CPU job, score260.py score over the layers (adni/stage260/layers) and stage 251's four
# codes, each read by stage 187's reader as it is (old) and with its grids widened (wide). Submitted by wait_s260_l.sh
# once the layers are done. Run inside Run:ai:
#   bash out/burden_feasibility_20261102/stage260/job_s260_l_score.sh
# Writes adni/stage260/score_l.json (aggregates only); refuses if any file it wrote holds a subject ID.
# Stage 251's job_s251_score.sh, adapted.
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage260
export PYTHONPATH=$D/stage260:$D/stage251:$D/stage187:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 THREADS=16
export PYTHONWARNINGS=ignore
mkdir -p "$O/logs"
echo "$(date '+%F %T') stage 260 parts L and W scoring on $(hostname)"
python -c "import score260, score251, retrain, recross, width, adni_anchors, own_parts, shared_measures, code_to_code, panel_check
assert score260.__file__.endswith('/stage260/score260.py'), score260.__file__
assert score251.__file__.endswith('/stage251/score251.py'), score251.__file__
for m in (retrain, recross, width, adni_anchors, own_parts, shared_measures, code_to_code):
    assert m.__file__.endswith('/stage187/' + m.__name__ + '.py'), m.__file__
assert panel_check.__file__.endswith('/stage90/panel_check.py'), panel_check.__file__  # the checkout keeps it in stage90/
print('score260.py from stage260, score251.py from stage251; the readout from stage187')"
python "$D/stage260/score260.py" score "$O/score_l.json" --adni "$A" --bank2 "$A/bank_n4_96" \
    --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
    --manifest "$A/bank_n4_64/manifest.csv" > "$O/logs/score_l.log" 2>&1
grep -E '^(loaded|anatomy|SCORE)' "$O/logs/score_l.log" | cut -c1-200 || true
for f in "$O/score_l.json" "$O/logs/score_l.log"; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then echo "$f holds a subject ID"; exit 1; fi
done
grep -q '^SCORE' "$O/logs/score_l.log" || { echo "stage 260 parts L and W scoring did not finish"; exit 1; }
echo "$(date '+%F %T') stage 260 parts L and W scoring DONE"

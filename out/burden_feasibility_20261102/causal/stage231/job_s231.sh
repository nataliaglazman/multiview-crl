#!/bin/bash
# Stage 231 inside one CPU-only Run:ai job (rules in causal/stage231/NOTES.md, written 16 Dec 11:35 before any result):
# stage 209 at 64 units. Each 64-unit code's gain over FreeSurfer's table (with ASHS ICV and acquisition) in predicting
# the ASHS subfields, fitted inside one cross-fit, for the 1 mm and 2 mm contrastive and autoencoder codes and for the
# three 2 mm codes with each 1 mm code added; stage 209's 20-unit groups re-read on the same subjects (gate A); tau
# described. score231.py and stage 209's unchanged incremental209.py and subfields208.py from stage231/; the readout's
# modules from the checkout's stage187/ and stage90/panel_check.py (submit_s231.sh checks them). Only score.json,
# inputs.txt and the logs (aggregates over subjects) are meant to leave the cluster.
#   bash out/burden_feasibility_20261102/stage231/job_s231.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage231
export PYTHONPATH=$D/stage231:$D/stage187:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONWARNINGS=ignore
mkdir -p "$O/logs"
echo "$(date '+%F %T') stage 231 on $(hostname)"
python -c "import score231, incremental209, subfields208, retrain, recross, width, adni_anchors, code_to_code, own_parts
import shared_measures, adni_audit, adni_confounding, panel_check
for m in (score231, incremental209, subfields208):
    assert m.__file__.endswith('/stage231/' + m.__name__ + '.py'), m.__file__
for m in (retrain, recross, width, adni_anchors, code_to_code, own_parts, shared_measures, adni_audit, adni_confounding):
    assert m.__file__.endswith('/stage187/' + m.__name__ + '.py'), m.__file__
assert panel_check.__file__.endswith('/stage90/panel_check.py'), panel_check.__file__
print('score231.py, incremental209.py and subfields208.py from stage231; the readout from stage187; panel_check from stage90')"
(cd "$A" && sha256sum stage150/c64/exports/adni_n4_96_codebatch_predict1_c64_20k_j3_s{42,1,2}.npz \
    stage210/exports/adni_n4_192_codebatch_predict1_c64_20k_j6_s{42,1,2}.npz stage175/ae96_u64_s{42,1,2}/trained.npz \
    stage180/ae192_u64_s{42,1,2}/trained.npz \
    stage131/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_s{42,1,2}.npz \
    stage157/exports/adni_n4_192_codebatch_predict1_c20_20k_j6_s{42,1,2}.npz stage157/ae96_u20_s{42,1,2}/trained.npz \
    stage157/ae192_u20_s{42,1,2}/trained.npz stage208/tables/*.csv) > "$O/inputs.txt"
python "$D/stage231/score231.py" score "$O/score.json" --adni "$A" --tables "$A/stage208/tables" \
    --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
    --manifest "$A/bank_n4_64/manifest.csv" > "$O/logs/score.log" 2>&1
grep -E '^(gate|subfields|SCORE)' "$O/logs/score.log" | cut -c1-250 || true
for f in "$O/score.json" "$O/inputs.txt" "$O"/logs/*.log; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then echo "$f holds a subject ID"; exit 1; fi
done
echo "$(date '+%F %T') stage 231 DONE"

#!/bin/bash
# Stage 208 inside one CPU-only Run:ai job (rules in causal/stage208/NOTES.md, written 14 Dec about 13:00 before any
# result): the hippocampal subfields (ASHS) beyond FreeSurfer's table and acquisition, and tau PET (described), read
# from the 1 mm and 2 mm contrastive and autoencoder codes and from the three 2 mm codes with each 1 mm code added
# (stage 187's readout). subfields208.py from stage208/; the readout's modules from the checkout's stage187/ and
# stage90/panel_check.py (submit_s208.sh checks them). Only score.json, inputs.txt and the logs (aggregates over subjects) are
# meant to leave the cluster.
#   bash out/burden_feasibility_20261102/stage208/job_s208.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage208
export PYTHONPATH=$D/stage208:$D/stage187:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONWARNINGS=ignore
mkdir -p "$O/logs"
echo "$(date '+%F %T') stage 208 on $(hostname)"
python -c "import subfields208, retrain, recross, width, adni_anchors, code_to_code, own_parts, shared_measures, adni_audit
import adni_confounding, panel_check
assert subfields208.__file__.endswith('/stage208/subfields208.py'), subfields208.__file__
for m in (retrain, recross, width, adni_anchors, code_to_code, own_parts, shared_measures, adni_audit, adni_confounding):
    assert m.__file__.endswith('/stage187/' + m.__name__ + '.py'), m.__file__
assert panel_check.__file__.endswith('/stage90/panel_check.py'), panel_check.__file__
print('subfields208.py from stage208; the readout from stage187; panel_check from stage90')"
(cd "$A" && sha256sum stage131/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_s{42,1,2}.npz \
    stage157/exports/adni_n4_192_codebatch_predict1_c20_20k_j6_s{42,1,2}.npz stage157/ae96_u20_s{42,1,2}/trained.npz \
    stage157/ae192_u20_s{42,1,2}/trained.npz stage208/tables/*.csv) > "$O/inputs.txt"
python "$D/stage208/subfields208.py" score "$O/score.json" --adni "$A" --tables "$O/tables" \
    --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
    --manifest "$A/bank_n4_64/manifest.csv" > "$O/logs/score.log" 2>&1
grep -E '^(gate|subfields|SCORE)' "$O/logs/score.log" | cut -c1-250 || true
for f in "$O/score.json" "$O/inputs.txt" "$O"/logs/*.log; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then echo "$f holds a subject ID"; exit 1; fi
done
echo "$(date '+%F %T') stage 208 DONE"

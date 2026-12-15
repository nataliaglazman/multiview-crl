#!/bin/bash
# Stage 207 inside one CPU-only Run:ai job (rules in causal/stage207/NOTES.md, written 14 Dec about 11:15 before any
# result): for each of stage 157's three 1 mm and stage 131's three 2 mm contrastive codes, what its own resolution's
# other seeds predict of it beyond what the other resolution's codes predict (stage 188's kernel readout), and the
# naming of that added part (anatomy and acquisition). resolution207.py and memorisation.py from stage207/; the label
# modules from the checkout's stage187/ (submit_s207.sh checks them). Only score.json, inputs.txt and the logs
# (aggregates over subjects) are meant to leave the cluster.
#   bash out/burden_feasibility_20261102/stage207/job_s207.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage207
export PYTHONPATH=$D/stage207:$D/stage187:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONWARNINGS=ignore
mkdir -p "$O/logs"
echo "$(date '+%F %T') stage 207 on $(hostname)"
python -c "import resolution207, memorisation, adni_anchors, adni_audit, own_parts, shared_measures, adni_confounding
for m in (resolution207, memorisation):
    assert m.__file__.endswith('/stage207/' + m.__name__ + '.py'), m.__file__
for m in (adni_anchors, adni_audit, own_parts, shared_measures, adni_confounding):
    assert m.__file__.endswith('/stage187/' + m.__name__ + '.py'), m.__file__
print('resolution207.py and memorisation.py from stage207; the label modules from stage187')"
(cd "$A" && sha256sum stage157/exports/adni_n4_192_codebatch_predict1_c20_20k_j6_s{42,1,2}.npz \
    stage131/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_s{42,1,2}.npz) > "$O/inputs.txt"
python "$D/stage207/resolution207.py" score "$O/score.json" --adni "$A" \
    --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
    --manifest "$A/bank_n4_64/manifest.csv" > "$O/logs/score.log" 2>&1
grep -E '^(gate I|1mm|2mm|naming|SCORE)' "$O/logs/score.log" | cut -c1-200 || true
for f in "$O/score.json" "$O/inputs.txt" "$O"/logs/*.log; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then echo "$f holds a subject ID"; exit 1; fi
done
echo "$(date '+%F %T') stage 207 DONE"

#!/bin/bash
# Stage 143 inside one CPU-only Run:ai job (rules in HANDOFF section 6, written 7 Dec about 10:08 and amended about
# 10:09, before any result): the part of seed 42's 20-unit code that the autoencoders cannot predict and the other seeds
# can, read against five label families and correlated with the bank's voxels. name_content.py beside this script, with
# its pinned modules. Only score.json and maps.npz (aggregates over subjects) are meant to leave the cluster.
#   bash out/burden_feasibility_20261102/stage143/job_s143.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage143
export PYTHONPATH=$D/stage143:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 THREADS=16
mkdir -p "$O/logs"
echo "$(date '+%F %T') stage 143 on $(hostname)"
python -c "import name_content as N, adni_anchors, added_value, code_to_code, own_parts, shared_measures
import adni_confounding, biomarker_graph, adni_audit, nuisance
for m in (N, adni_anchors, added_value, code_to_code, own_parts, shared_measures, adni_confounding, biomarker_graph,
          adni_audit, nuisance):
    assert m.__file__.endswith('/stage143/' + m.__name__ + '.py'), m.__file__
print('name_content.py and its nine pinned modules, from stage143')"
python "$D/stage143/name_content.py" score "$O/score.json" "$O/maps.npz" --exports "$A/stage131/exports" \
    --ae64 "$A/stage120/trained.npz" --ae16 "$A/stage115b_autoencoder/trained.npz" \
    --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
    --manifest "$A/bank_n4_64/manifest.csv" --demographics "$A/stage112b/demographics.csv" \
    --apoe "$A/stage112b/apoe.csv" --plasma "$A/stage115/upenn_plasma.csv" --mmse "$A/stage115/mmse.csv" \
    --bank "$A/bank_n4_64" --stage141 "$A/stage141/score.json" > "$O/logs/score.log" 2>&1
if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$O/score.json"; then echo "score.json holds a subject ID"; exit 1; fi
python -c "import numpy as np, re, sys
m = np.load('$O/maps.npz')
bad = [k for k in m.files if re.search(r'\d{3}_S_\d', k) or m[k].dtype != np.float16 or m[k].shape != (64, 64, 64)]
sys.exit('maps.npz holds something other than 64^3 float16 maps: ' + str(bad)) if bad else None
open('$O/maps_check.txt', 'w').write('ok: ' + str(len(m.files)) + ' maps, 64^3 float16, keys ' + ' '.join(m.files) + '\n')
print('maps checked:', len(m.files), 'maps')"
echo "$(date '+%F %T') stage 143 DONE"

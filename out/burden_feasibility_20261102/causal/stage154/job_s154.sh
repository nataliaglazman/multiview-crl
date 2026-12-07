#!/bin/bash
# Stage 154 inside one CPU-only Run:ai job (rules in HANDOFF section 6, written 7 Dec about 22:45, before any result).
# Part A: stage 141's gap with each autoencoder and each partner given both scans (rule V). Part B: the 64^3
# autoencoder's own left-over (stage 148's arm A1, built as stage 143 builds its content), named and read from each
# scan's image (rules D, N and X). both_views.py beside this script, with its pinned modules. It needs stage 148's two
# new 64^3 autoencoder seeds. Only score.json and maps.npz (aggregates over subjects) are meant to leave the cluster.
#   bash out/burden_feasibility_20261102/stage154/job_s154.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage154
export PYTHONPATH=$D/stage154:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 THREADS=16
mkdir -p "$O/logs"
echo "$(date '+%F %T') stage 154 on $(hostname)"
python -c "import both_views as B, swap_tests, leftover_tests, more_labels, name_content, adni_anchors, added_value
import code_to_code, own_parts, shared_measures, adni_confounding, biomarker_graph, adni_audit, nuisance
for m in (B, swap_tests, leftover_tests, more_labels, name_content, adni_anchors, added_value, code_to_code, own_parts,
          shared_measures, adni_confounding, biomarker_graph, adni_audit, nuisance):
    assert m.__file__.endswith('/stage154/' + m.__name__ + '.py'), m.__file__
print('both_views.py and its thirteen pinned modules, from stage154')"
for seed in 1 2; do
    test -s "$A/stage148/ae64_s$seed/trained.npz" || { echo "missing $A/stage148/ae64_s$seed/trained.npz"; exit 1; }
done
python "$D/stage154/both_views.py" score "$O/score.json" "$O/maps.npz" --exports "$A/stage131/exports" \
    --ae64 "$A/stage120/trained.npz" --ae64s1 "$A/stage148/ae64_s1/trained.npz" \
    --ae64s2 "$A/stage148/ae64_s2/trained.npz" --ae16 "$A/stage115b_autoencoder/trained.npz" \
    --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
    --manifest "$A/bank_n4_64/manifest.csv" --demographics "$A/stage112b/demographics.csv" \
    --apoe "$A/stage112b/apoe.csv" --plasma "$A/stage115/upenn_plasma.csv" --mmse "$A/stage115/mmse.csv" \
    --bank "$A/bank_n4_64" > "$O/logs/score.log" 2>&1
if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$O/score.json"; then echo "score.json holds a subject ID"; exit 1; fi
python -c "import numpy as np, re, sys
m = np.load('$O/maps.npz')
bad = [k for k in m.files if re.search(r'\d{3}_S_\d', k) or m[k].dtype != np.float16 or m[k].shape != (64, 64, 64)]
sys.exit('maps.npz holds something other than 64^3 float16 maps: ' + str(bad)) if bad else None
open('$O/maps_check.txt', 'w').write('ok: ' + str(len(m.files)) + ' maps, 64^3 float16, keys ' + ' '.join(m.files) + '\n')
print('maps checked:', len(m.files), 'maps')"
echo "$(date '+%F %T') stage 154 DONE"

#!/bin/bash
# Stage 144 inside one Run:ai A100 job (rules in HANDOFF section 6, written 7 Dec about 10:24, before any result).
# Part A counts the bank's FLAIR protocols. Part B trains the 2 mm autoencoder: train_ae.py, stage 120's network with
# a 96^3 edge, on bank_n4_96. Part C runs high_res.py: stages 139-143's comparisons at 3 mm and 2 mm, paired. Only
# flair.json, training.json, score.json and maps.npz (aggregates) are meant to leave the cluster.
#   bash out/burden_feasibility_20261102/stage144/job_s144.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage144
export PYTHONPATH=$D/stage144:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1
mkdir -p "$O/logs"
echo "$(date '+%F %T') stage 144 on $(hostname)"
python -c "import numpy, torch; print('numpy', numpy.__version__, '| torch', torch.__version__, '| cuda', torch.cuda.is_available())"
python -c "import high_res as H, adni_anchors, added_value, code_to_code, name_content, own_parts, shared_measures
import adni_confounding, biomarker_graph, adni_audit, nuisance
for m in (H, adni_anchors, added_value, code_to_code, name_content, own_parts, shared_measures, adni_confounding,
          biomarker_graph, adni_audit, nuisance):
    assert m.__file__.endswith('/stage144/' + m.__name__ + '.py'), m.__file__
print('high_res.py and its ten pinned modules, from stage144')"
TABLES=(--anchors "$A/stage105/anchors.csv" --manifest "$A/bank_n4_64/manifest.csv")
echo "$(date '+%F %T') part A: FLAIR protocols"
OMP_NUM_THREADS=4 python "$D/stage144/high_res.py" flair "$O/flair.json" "${TABLES[@]}" --exports "$A/stage131/exports" \
    > "$O/logs/flair.log" 2>&1
tail -1 "$O/logs/flair.log"
echo "$(date '+%F %T') part B: the 2 mm autoencoder"
if [[ ! -s $O/ae96/training.json ]]; then
    OMP_NUM_THREADS=8 python "$D/stage144/train_ae.py" "$A/bank_n4_96" "$O/ae96" --device cuda > "$O/logs/train.log" 2>&1
fi
cp "$O/ae96/training.json" "$O/training.json"
grep -E '^(t1|flair) ' "$O/logs/train.log" | cut -c1-160 || true
echo "$(date '+%F %T') part C: the comparisons"
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 THREADS=16
python "$D/stage144/high_res.py" score "$O/score.json" "$O/maps.npz" --exports "$A/stage131/exports" \
    --ae64 "$A/stage120/trained.npz" --ae96 "$O/ae96/trained.npz" --bank3 "$A/bank_n4_64" --bank2 "$A/bank_n4_96" \
    "${TABLES[@]}" --freesurfer "$A/stage138/freesurfer.csv" --demographics "$A/stage112b/demographics.csv" \
    --apoe "$A/stage112b/apoe.csv" --plasma "$A/stage115/upenn_plasma.csv" --mmse "$A/stage115/mmse.csv" \
    --stage141 "$A/stage141/score.json" > "$O/logs/score.log" 2>&1
for f in "$O/score.json" "$O/flair.json" "$O/training.json"; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then echo "$f holds a subject ID"; exit 1; fi
done
python -c "import numpy as np, re, sys
m = np.load('$O/maps.npz')
bad = [k for k in m.files if re.search(r'\d{3}_S_\d', k) or m[k].dtype != np.float16 or m[k].shape != (96, 96, 96)]
sys.exit('maps.npz holds something other than 96^3 float16 maps: ' + str(bad)) if bad else None
open('$O/maps_check.txt', 'w').write('ok: ' + str(len(m.files)) + ' maps, 96^3 float16, keys ' + ' '.join(m.files) + '\n')
print('maps checked:', len(m.files), 'maps')"
echo "$(date '+%F %T') stage 144 DONE"

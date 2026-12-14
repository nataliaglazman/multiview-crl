#!/bin/bash
# Stage 148 inside one Run:ai A100 job (rules in HANDOFF section 6, written 7 Dec about 13:35 and amended about 13:38,
# before any result). Part A trains two more 64^3 autoencoder seeds (1 and 2) with stage 120's train.py, unchanged. Part
# B runs swap_tests.py: stage 147's association under a strong base, with the roles swapped, with acquisition. Only
# score.json and the two training.json (aggregates) are meant to leave the cluster.
#   bash out/burden_feasibility_20261102/stage148/job_s148.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage148
export PYTHONPATH=$D/stage148:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1
mkdir -p "$O/logs"
echo "$(date '+%F %T') stage 148 on $(hostname)"
python -c "import numpy, torch; print('numpy', numpy.__version__, '| torch', torch.__version__, '| cuda', torch.cuda.is_available())"
python -c "import swap_tests as S, leftover_tests, more_labels, name_content, adni_anchors, added_value, code_to_code
import adni_confounding, biomarker_graph, adni_audit
for m in (S, leftover_tests, more_labels, name_content, adni_anchors, added_value, code_to_code, adni_confounding,
          biomarker_graph, adni_audit):
    assert m.__file__.endswith('/stage148/' + m.__name__ + '.py'), m.__file__
print('swap_tests.py and its pinned modules, from stage148')"
for seed in 1 2; do
    echo "$(date '+%F %T') part A: the 64^3 autoencoder, seed $seed"
    if [[ ! -s $O/ae64_s$seed/training.json ]]; then
        OMP_NUM_THREADS=8 python "$D/stage120/train.py" "$A/bank_n4_64" "$O/ae64_s$seed" --seed "$seed" --device cuda \
            > "$O/logs/train_s$seed.log" 2>&1
    fi
    cp "$O/ae64_s$seed/training.json" "$O/training$seed.json"
    grep -E '^(t1|flair) ' "$O/logs/train_s$seed.log" | cut -c1-160 || true
done
echo "$(date '+%F %T') part B: the arms"
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 THREADS=16
python "$D/stage148/swap_tests.py" score "$O/score.json" --exports "$A/stage131/exports" \
    --ae64 "$A/stage120/trained.npz" --ae64s1 "$O/ae64_s1/trained.npz" --ae64s2 "$O/ae64_s2/trained.npz" \
    --ae16 "$A/stage115b_autoencoder/trained.npz" --scans "$A/stage105/anchors.csv" \
    --manifest "$A/bank_n4_64/manifest.csv" --demographics "$A/stage112b/demographics.csv" \
    --apoe "$A/stage112b/apoe.csv" --plasma "$A/stage115/upenn_plasma.csv" --mmse "$A/stage115/mmse.csv" \
    --tables "$A/stage146/tables" > "$O/logs/score.log" 2>&1
for f in "$O/score.json" "$O/training1.json" "$O/training2.json"; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then echo "$f holds a subject ID"; exit 1; fi
done
echo "$(date '+%F %T') stage 148 DONE"

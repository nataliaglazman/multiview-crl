#!/bin/bash
# Stage 157 step 4's three-seed rerun (10 Dec amendment 3: once seed 42's 1 mm export is on Run:ai, step 4 runs again
# unchanged). This is job_s157d.sh (d33e8eb99ab8) with only its output folder changed (step4_3seeds), so the
# provisional two-seed reading in adni/stage157/step4 is kept.
# Stage 157 step 4 inside one Run:ai CPU job (rules in stage 157's notes: written 8 Dec about 09:35, amended 8 Dec about
# 12:30 and 10 Dec about 12:30, before any step 4 result). Two parts, each its own job:
#   job_s157e.sh core       stage 131's anchor readout (score_codes.py) on the 2 mm and 1 mm codes, then compare157.py
#                           score: C1-C4 at 2 mm against 1 mm with the 20-unit autoencoders, the replicas' cells and
#                           the 1 mm maps. Writes anchors.json, score.json, maps.npz and maps_check.txt.
#   job_s157e.sh described  compare157.py described (stage 154's both-scan gap, stage 148's swapped arm) and stage 109's
#                           TwoNN on the 20-unit codes. Writes described.json and twonn.json.
# The 1 mm seeds are those exported to adni/stage157/exports. Only those files (aggregates) and the logs are meant to
# leave the cluster.
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage157/step4_3seeds
WHAT=$1
export PYTHONPATH=$D/stage157:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1
threads() { export OMP_NUM_THREADS=$1 OPENBLAS_NUM_THREADS=$1 MKL_NUM_THREADS=$1 THREADS=$1; }
mkdir -p "$O/logs"
echo "$(date '+%F %T') stage 157 step 4 ($WHAT) on $(hostname)"
python -c "import compare157, high_res, adni_anchors, added_value, code_to_code, name_content, own_parts, shared_measures
import adni_confounding, biomarker_graph, adni_audit, nuisance, both_views, swap_tests, leftover_tests, more_labels
for m in (compare157, high_res, adni_anchors, added_value, code_to_code, name_content, own_parts, shared_measures,
          adni_confounding, biomarker_graph, adni_audit, nuisance, both_views, swap_tests, leftover_tests, more_labels):
    assert m.__file__.endswith('/stage157/' + m.__name__ + '.py'), m.__file__
print('compare157.py and its pinned modules, from stage157')"
SEEDS1=$(python -c "import compare157 as C; print(' '.join(map(str, C.seeds_present('$A/stage157/exports'))))")
echo "1 mm seeds exported: $SEEDS1"
TABLES=(--anchors "$A/stage105/anchors.csv" --manifest "$A/bank_n4_64/manifest.csv"
    --demographics "$A/stage112b/demographics.csv" --apoe "$A/stage112b/apoe.csv" --plasma "$A/stage115/upenn_plasma.csv"
    --mmse "$A/stage115/mmse.csv")
EXPORTS=(--exports2 "$A/stage131/exports" --exports1 "$A/stage157/exports" --ae-dir "$A/stage157")
codes=()
for s in 42 1 2; do codes+=("2mm_s$s=$A/stage131/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_s$s.npz"); done
for s in $SEEDS1; do codes+=("1mm_s$s=$A/stage157/exports/adni_n4_192_codebatch_predict1_c20_20k_j6_s$s.npz"); done
check_ids() {
    for f in "$@"; do
        if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then echo "$f holds a subject ID"; exit 1; fi
    done
}
if [ "$WHAT" = core ]; then
    threads 16
    echo "$(date '+%F %T') anchors: stage 131's score_codes.py on ${#codes[@]} codes"
    python "$D/stage157/score_codes.py" "$O/anchors.json" --anchors "$A/stage105/anchors.csv" \
        --manifest "$A/bank_n4_64/manifest.csv" --codes "${codes[@]}" > "$O/logs/anchors.log" 2>&1
    grep -E "^panel_check|^SCORE" "$O/logs/anchors.log" || true
    echo "$(date '+%F %T') C1-C4"
    python "$D/stage157/compare157.py" score "$O/score.json" "$O/maps.npz" "${EXPORTS[@]}" \
        --ae96 "$A/stage144/ae96/trained.npz" --bank2 "$A/bank_n4_96" --bank1 "$A/bank_n4_192" \
        --freesurfer "$A/stage138/freesurfer.csv" "${TABLES[@]}" > "$O/logs/score.log" 2>&1
    grep -E "^C[1-4]|^SCORE" "$O/logs/score.log" | cut -c1-200 || true
    check_ids "$O/anchors.json" "$O/score.json"
    python -c "import numpy as np, re, sys
m = np.load('$O/maps.npz')
bad = [k for k in m.files if re.search(r'\d{3}_S_\d', k) or m[k].dtype != np.float16 or m[k].shape != (192, 192, 192)]
sys.exit('maps.npz holds something other than 192^3 float16 maps: ' + str(bad)) if bad or not m.files else None
open('$O/maps_check.txt', 'w').write('ok: ' + str(len(m.files)) + ' maps, 192^3 float16, keys ' + ' '.join(m.files) + '\n')
print('maps checked:', len(m.files), 'maps')"
    echo "$(date '+%F %T') stage 157 step 4 core DONE"
elif [ "$WHAT" = described ]; then
    threads 16
    echo "$(date '+%F %T') stage 154's both-scan gap and stage 148's swapped arm"
    python "$D/stage157/compare157.py" described "$O/described.json" "${EXPORTS[@]}" --tables "$A/stage146/tables" \
        "${TABLES[@]}" > "$O/logs/described.log" 2>&1
    grep -E "^both scans|^A1 " "$O/logs/described.log" | cut -c1-200 || true
    echo "$(date '+%F %T') TwoNN (stage 109's adni_twonn.py, as stage 150 ran it)"
    threads 1
    python "$D/stage109/adni_twonn.py" score "$O/twonn.json" --manifest "$A/bank_n4_64/manifest.csv" \
        --anchors "$A/stage105/anchors.csv" --codes "${codes[@]}" > "$O/logs/twonn.log" 2>&1
    check_ids "$O/described.json" "$O/twonn.json"
    echo "$(date '+%F %T') stage 157 step 4 described DONE"
else
    echo "core or described"
    exit 1
fi

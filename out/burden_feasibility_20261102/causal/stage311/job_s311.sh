#!/bin/bash
# Stage 311 (rules in causal/stage311/NOTES.md, written 22 Dec 11:45 before this code or any result): one CPU job, reads
# only. score311.py score: the four-part split of the saved 1 mm codes, the directions of each model's own part, their
# maps over the 1 mm scans, the scanner check and the names. Nothing is trained. Run inside Run:ai:
#   bash out/burden_feasibility_20261102/stage311/job_s311.sh
# Writes adni/stage311/ (aggregates come back: score.json, maps.npz and the logs); refuses if score.json or a log holds a
# subject ID, or if maps.npz holds anything but numeric volumes. Stage 287's job_s287.sh, adapted.
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage311
SCORE_SHA=64412dd4fdd7
SPLIT_SHA=140fbe7bbb6f
mkdir -p "$O/logs"
trap 'echo "$(date "+%F %T") $(hostname) exit $?" >> "$O/logs/exits.txt"' EXIT
[ ! -e "$O/score.json" ] || { echo "REFUSED: $O/score.json already exists"; exit 2; }
check() { # FILE SHA
    [ "$(sha256sum "$1" | cut -c1-12)" = "$2" ] || { echo "REFUSED: $1 is not the checked $2"; exit 2; }
}
check $D/stage311/score311.py $SCORE_SHA
check $D/stage311/split311.py $SPLIT_SHA
# the names, FreeSurfer's table and the scanner settings: stage 287's functions and what they import, as its job pinned
check $D/stage287/score287.py df5dea72d0c0
check $D/stage287/core287.py 7cfb65dc6445
check $D/stage222/seed_stability.py daf32adad324
check $D/stage281/score281.py 89e58ef37959
check $D/stage281/core281.py f670bf5e227f
check $D/stage260/score260.py 1b4d75bfdf3e
check $D/stage251/score251.py ed7f0c2d2c2e
check $D/stage208/subfields208.py 107333f0ee06
check $D/stage90/panel_check.py 92e7c6423f08
check $D/stage90/pool_check.py 2f8b736fe7ea
check $D/residual.py a77c6515dc4f
check $D/stage187/adni_anchors.py da8b2c4ebbc8
check $D/stage187/added_value.py 87aa5e98256d
check $D/stage187/code_to_code.py 161ddf192cb7
check $D/stage187/biomarker_graph.py b1cf8e46d59c
check $D/stage187/more_labels.py d340517cffae
check $D/stage187/adni_confounding.py d63605f56b51
check $D/stage187/own_parts.py 11daf0021267
check $D/stage187/shared_measures.py bc51d9a6b49d
check $D/stage187/adni_audit.py c9dd99300fd3
check $D/stage187/new_labels.py 44c450facc6a
check $D/stage187/swap_tests.py e37c6a4771c6
check $D/stage187/width.py ffd8cc89842d
check $D/stage187/recross.py 857090ee660a
check $D/stage187/leftover_tests.py 51b4f2e4ca55
check $D/stage187/name_content.py fcbf9d40fcc7
check $D/stage187/both_views.py e936a4107855
check $D/stage187/verify.py 2a21e3adeca0
check $D/stage187/measure_names.json f77dc4947c20
# stage222/ goes last, as in stage 287: its warm.py and memorisation.py must not shadow the checkout's and stage187's
export PYTHONPATH=$D/stage311:$D/stage287:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D:out/regional_pilot_20261028/shim:.:$D/stage222
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 THREADS=2
echo "$(date '+%F %T') stage 311 on $(hostname), $(nproc) CPUs; score311.py $SCORE_SHA, split311.py $SPLIT_SHA"
python - <<'PYEOF'
import importlib

import numpy, scipy, sklearn  # noqa: E401

want = {"score311": "stage311", "split311": "stage311", "score287": "stage287", "core287": "stage287",
        "seed_stability": "stage222", "score281": "stage281", "core281": "stage281", "subfields208": "stage208",
        "swap_tests": "stage187", "adni_anchors": "stage187", "own_parts": "stage187", "shared_measures": "stage187",
        "added_value": "stage187", "biomarker_graph": "stage187", "more_labels": "stage187", "new_labels": "stage187",
        "adni_audit": "stage187", "width": "stage187"}
for m, d in want.items():
    f = importlib.import_module(m).__file__
    assert f.split("/")[-2] == d, (m, f)
print("modules from", sorted(set(want.values())), "numpy", numpy.__version__, "scipy", scipy.__version__)
PYEOF
python "$D/stage311/score311.py" score "$O" --adni "$A" --bank "$A/bank_n4_192" --processes 8 --threads 14 \
    --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
    --manifest "$A/bank_n4_64/manifest.csv" --demographics "$A/stage112b/demographics.csv" \
    --apoe "$A/stage112b/apoe.csv" --plasma "$A/stage115/upenn_plasma.csv" --mmse "$A/stage115/mmse.csv" \
    --tables146 "$A/stage146/tables" --tables173 "$A/stage173/tables" \
    --ashs "$A/stage208/tables/ADNI_PICSLASHS_14Dec2026.csv" > "$O/logs/score.log" 2>&1
grep -q 'SCORE written' "$O/logs/score.log" || { echo "the scorer did not finish"; exit 1; }
n=$(cat "$O/score.json" "$O/logs/score.log" | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true)
[ "$n" = 0 ] || { echo "REFUSED: the outputs hold a subject ID ($n lines)"; exit 3; }
python - "$O/maps.npz" <<'PYEOF' || { echo "REFUSED: maps.npz holds something other than numeric volumes"; exit 3; }
import sys

import numpy as np

with np.load(sys.argv[1], allow_pickle=False) as d:
    for k in d.files:
        assert d[k].dtype in (np.float16, np.bool_) and d[k].shape in ((96,) * 3, (192,) * 3, (64,) * 3), (k, d[k].shape)
    print(f"maps.npz: {len(d.files)} volumes, all numeric")
PYEOF
echo "$(date '+%F %T') stage 311 DONE"

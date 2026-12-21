#!/bin/bash
# Stage 281 (rules in causal/stage281/NOTES.md, written 20 Dec before this code or any result): one CPU job, reads only.
# score281.py score reads every ADNI label we hold (FreeSurfer's table, whole and own parts; the clinical labels of
# stages 142, 146, 173 and 208) from R_stop (stage 272's exports at its stops), ae512 (stage 175), ae512's untrained
# twins and the image's 64 components, by stage 187's reader with stage 260 W's grids. Nothing is trained. Run inside
# Run:ai:
#   bash out/burden_feasibility_20261102/stage281/job_s281.sh
# Writes adni/stage281/ (aggregates come back: score.json and the logs); refuses if any of those holds a subject ID.
# Every exit is recorded in adni/stage281/logs/exits.txt (Run:ai retries a failed pod and overwrites its log).
# Stage 260's job_s260_l_score.sh, adapted.
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage281
SCORE_SHA=89e58ef37959
CORE_SHA=f670bf5e227f
mkdir -p "$O/logs"
trap 'echo "$(date "+%F %T") $(hostname) exit $?" >> "$O/logs/exits.txt"' EXIT
check() { # FILE SHA
    [ "$(sha256sum "$1" | cut -c1-12)" = "$2" ] || { echo "REFUSED: $1 is not the checked $2"; exit 2; }
}
check $D/stage281/score281.py $SCORE_SHA
check $D/stage281/core281.py $CORE_SHA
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
export PYTHONPATH=$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 THREADS=16
export PYTHONWARNINGS=ignore
echo "$(date '+%F %T') stage 281 on $(hostname); score281.py $SCORE_SHA, core281.py $CORE_SHA"
python - <<'EOF'
import importlib

want = {"score281": "stage281", "core281": "stage281", "score260": "stage260", "score251": "stage251",
        "subfields208": "stage208", "panel_check": "stage90", "pool_check": "stage90",
        "residual": "burden_feasibility_20261102"}
want.update({m: "stage187" for m in ("adni_anchors", "added_value", "code_to_code", "biomarker_graph", "more_labels",
                                     "adni_confounding", "own_parts", "shared_measures", "adni_audit", "new_labels",
                                     "swap_tests", "width", "recross", "leftover_tests", "name_content",
                                     "both_views", "verify")})
for m, d in want.items():
    f = importlib.import_module(m).__file__
    assert f.split("/")[-2] == d, (m, f)
print("modules from", sorted(set(want.values())))
EOF
python "$D/stage281/score281.py" score "$O/score.json" --adni "$A" --bank2 "$A/bank_n4_96" \
    --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
    --manifest "$A/bank_n4_64/manifest.csv" --demographics "$A/stage112b/demographics.csv" \
    --apoe "$A/stage112b/apoe.csv" --plasma "$A/stage115/upenn_plasma.csv" --mmse "$A/stage115/mmse.csv" \
    --tables146 "$A/stage146/tables" --tables173 "$A/stage173/tables" \
    --ashs "$A/stage208/tables/ADNI_PICSLASHS_14Dec2026.csv" > "$O/logs/score.log" 2>&1
grep -q '^SCORE ' "$O/logs/score.log" || { echo "the scorer did not finish"; exit 1; }
n=$(cat "$O/score.json" "$O/logs/score.log" | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true)
[ "$n" = 0 ] || { echo "REFUSED: the outputs hold a subject ID ($n lines)"; exit 3; }
echo "$(date '+%F %T') stage 281 DONE"

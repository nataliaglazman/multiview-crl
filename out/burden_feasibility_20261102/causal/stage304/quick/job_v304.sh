#!/bin/bash
# Stage 304, quick check V (rules in causal/stage304/NOTES.md, written before this code or any result): one CPU job, reads
# only, nothing trained: stage 290's 1 mm codes and stage 251's pair that differs only in the loss. Run inside Run:ai:
#   bash out/burden_feasibility_20261102/stage304/quick/job_v304.sh
# Writes adni/stage304/finer/ (group results only); refuses if an output holds a subject ID. The 2 mm
# reads of R_stop and ae512 are quick check Q's (adni/stage304/quick/parts). job_w304.sh, adapted.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
export D=out/burden_feasibility_20261102
export A=$D/adni
export O=$A/stage304/finer
mkdir -p "$O/logs" "$O/parts"
trap 'c=$?; echo "$(date "+%F %T") $(hostname) exit $c" >> "$O/logs/exits.txt"' EXIT
check() { # FILE SHA
    [ "$(sha256sum "$1" | cut -c1-12)" = "$2" ] || { echo "REFUSED: $1 is not the checked $2"; exit 2; }
}
check $D/stage304/quick/both304.py 584935bd9093
check $D/stage304/quick/finer304.py 3100fccdfd16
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
export PYTHONPATH=$D/stage304/quick:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 THREADS=4 PYTHONWARNINGS=ignore
W=$D/stage304/quick/finer304.py
echo "$(date '+%F %T') quick check V on $(hostname)"
python - <<'PY'
import importlib

want = {"both304": "quick", "finer304": "quick", "score281": "stage281", "core281": "stage281", "score260": "stage260", "score251": "stage251",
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
PY
one() { # read|gate CODE TABLE [HOW]
    local out="$O/parts/$2_$3_${4:-}.npz" how=(--how "${4:-}")
    if [ "$1" = gate ]; then out="$O/parts/gate_$2_$3.json"; how=(); fi
    python "$D/stage304/quick/finer304.py" "$1" "$out" --code "$2" --table "$3" "${how[@]}" \
        --ref281 "$A/stage281/score.json" --adni "$A" --bank2 "$A/bank_n4_96" --anchors "$A/stage105/anchors.csv" \
        --freesurfer "$A/stage138/freesurfer.csv" --manifest "$A/bank_n4_64/manifest.csv" \
        --demographics "$A/stage112b/demographics.csv" --apoe "$A/stage112b/apoe.csv" \
        --plasma "$A/stage115/upenn_plasma.csv" --mmse "$A/stage115/mmse.csv" --tables146 "$A/stage146/tables" \
        --tables173 "$A/stage173/tables" --ashs "$A/stage208/tables/ADNI_PICSLASHS_14Dec2026.csv" \
        > "$O/logs/$1_$2_$3_${4:-}.log" 2>&1
}
export -f one
{
    for c in R1 E P A1 A2; do for t in whole own; do echo "gate $c $t"; done; done
    for c in R1 E P A1 A2; do for t in whole own wmh; do for h in both T1 FLAIR; do echo "read $c $t $h"; done; done; done
} | xargs -P 8 -L 1 bash -c 'one "$@"' _
echo "$(date '+%F %T') every code is read"
python "$W" join "$O/result.json" --parts "$O/parts" --partsq "$A/stage304/quick/parts" --ref281 "$A/stage281/score.json" \
    --ref290 "$A/stage290/score.json" --ref251 "$A/stage251/score.json" > "$O/logs/join.log" 2>&1
n=$(cat "$O/result.json" "$O"/parts/*.json "$O"/logs/*.log | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true)
[ "$n" = 0 ] || { echo "REFUSED: the outputs hold a subject ID ($n lines)"; exit 3; }
python "$W" rule "$O/result.json" --out "$O/rule.txt"
echo "$(date '+%F %T') quick check V DONE"

#!/bin/bash
# Stage 289 (rules in causal/stage289/NOTES.md, written 21 Dec before this code or any result): one CPU job, reads only.
# score289.py score: stage 287's codes (stage 272's R_stop at its stops, stage 175's ae512), the real leads recomputed
# with both readers, each R_stop seed's bent copy (stage 249's flow on its top 20) at every strength and its lead, what
# the bend alone costs, what reads around it, the bend's directions and a second set of flows. Nothing is trained. Run
# inside Run:ai:
#   bash out/burden_feasibility_20261102/stage289/job_s289.sh
# Writes adni/stage289/ (aggregates come back: score.json and the logs); refuses if score.json or a log holds a subject
# ID. Every exit is recorded in adni/stage289/logs/exits.txt (Run:ai retries a failed pod and overwrites its log). Stage
# 287's job_s287.sh, adapted (the same module checks: score287.load reads the codes).
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage289
SCORE_SHA=877a2ee0c9ab
CORE_SHA=29b11018f81d
mkdir -p "$O/logs"
trap 'echo "$(date "+%F %T") $(hostname) exit $?" >> "$O/logs/exits.txt"' EXIT
check() { # FILE SHA
    [ "$(sha256sum "$1" | cut -c1-12)" = "$2" ] || { echo "REFUSED: $1 is not the checked $2"; exit 2; }
}
check $D/stage289/score289.py $SCORE_SHA
check $D/stage289/core289.py $CORE_SHA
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
# stage222/ goes last: its warm.py and memorisation.py must not shadow the checkout's and stage187's
export PYTHONPATH=$D/stage289:$D/stage287:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D:out/regional_pilot_20261028/shim:.:$D/stage222
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 THREADS=16
export PYTHONWARNINGS=ignore
echo "$(date '+%F %T') stage 289 on $(hostname); score289.py $SCORE_SHA, core289.py $CORE_SHA"
python - <<'PYEOF'
import importlib

want = {"score289": "stage289", "core289": "stage289", "score287": "stage287", "core287": "stage287",
        "seed_stability": "stage222", "score281": "stage281", "core281": "stage281", "score260": "stage260",
        "score251": "stage251", "subfields208": "stage208", "panel_check": "stage90", "pool_check": "stage90"}
want.update({m: "stage187" for m in ("adni_anchors", "added_value", "code_to_code", "biomarker_graph", "more_labels",
                                     "adni_confounding", "own_parts", "shared_measures", "adni_audit", "new_labels",
                                     "swap_tests", "width", "recross", "leftover_tests", "name_content",
                                     "both_views", "verify")})
want["residual"] = "burden_feasibility_20261102"  # last: it puts its own folder first on the path
for m, d in want.items():
    f = importlib.import_module(m).__file__
    assert f.split("/")[-2] == d, (m, f)
print("modules from", sorted(set(want.values())))
PYEOF
python "$D/stage289/score289.py" score "$O" --adni "$A" --bank2 "$A/bank_n4_96" > "$O/logs/score.log" 2>&1
grep -q '^SCORE ' "$O/logs/score.log" || { echo "the scorer did not finish"; exit 1; }
n=$(cat "$O/score.json" "$O/logs/score.log" | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true)
[ "$n" = 0 ] || { echo "REFUSED: the outputs hold a subject ID ($n lines)"; exit 3; }
echo "$(date '+%F %T') stage 289 DONE"

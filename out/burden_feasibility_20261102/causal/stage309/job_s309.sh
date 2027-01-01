#!/bin/bash
# Stage 309 (rules in causal/stage309/NOTES.md, written before this code or any result): one CPU job, reads only, nothing trained.
# Stage 287's gap for E512 against P512, and stage 291's extra with the old cut and the same cut. Run inside Run:ai:
#   bash out/burden_feasibility_20261102/stage309/job_s309.sh
# Writes adni/stage309/ (group results only); refuses if an output holds a subject ID. job_s287.sh, adapted.
set -euo pipefail
cd "$(dirname "$0")/../../.."
export D=out/burden_feasibility_20261102
export A=$D/adni
export O=$A/stage309
mkdir -p "$O/logs" "$O/parts"
trap 'c=$?; echo "$(date "+%F %T") $(hostname) exit $c" >> "$O/logs/exits.txt"' EXIT
check() { # FILE SHA
    [ "$(sha256sum "$1" | cut -c1-12)" = "$2" ] || { echo "REFUSED: $1 is not the checked $2"; exit 2; }
}
check $D/stage309/score309.py 35e5ebad4f0c
check $D/stage287/core287.py 7cfb65dc6445
check $D/stage222/seed_stability.py daf32adad324
check $D/stage291/score291.py 88d230a9a56a
check $D/stage291/paired_inputs.py fe4303e6d76e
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
export PYTHONPATH=$D/stage309:$D/stage291:$D/stage287:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D:out/regional_pilot_20261028/shim:.:$D/stage222
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 THREADS=4 PYTHONWARNINGS=ignore
echo "$(date '+%F %T') stage 309 on $(hostname)"
python - <<'PY'
import importlib

want = {"score309": "stage309", "core287": "stage287", "seed_stability": "stage222", "score291": "stage291", "paired_inputs": "stage291",
        "score281": "stage281", "core281": "stage281", "code_to_code": "stage187", "adni_anchors": "stage187"}
for m, d in want.items():
    f = importlib.import_module(m).__file__
    assert f.split("/")[-2] == d, (m, f)
print("modules from", sorted(set(want.values())))
PY
one() { # NAME ARGS...
    local name=$1; shift
    python "$D/stage309/score309.py" "$1" "$O/parts/$name.json" "${@:2}" > "$O/logs/$name.log" 2>&1 || { echo "FAILED $name"; return 1; }
}
export -f one
{
    for p in EP RA EP10; do echo "gap_$p gap --pair $p --adni $A"; done
    for p in RA EP; do for h in old same; do echo "cut_${p}_$h cut --pair $p --how $h --adni $A"; done; done
    echo "aligned aligned"
} | xargs -P 8 -L 1 bash -c 'one "$@"' _
echo "$(date '+%F %T') every part is done"
python "$D/stage309/score309.py" join "$O/score.json" --parts "$O/parts" > "$O/logs/join.log" 2>&1
n=$(cat "$O/score.json" "$O"/logs/*.log | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true)
[ "$n" = 0 ] || { echo "REFUSED: the outputs hold a subject ID ($n lines)"; exit 3; }
python "$D/stage309/score309.py" rule "$O/score.json" --out "$O/rule.txt"
echo "$(date '+%F %T') stage 309 DONE"

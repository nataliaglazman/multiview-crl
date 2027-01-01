#!/bin/bash
# Stage 313's scoring (rules in causal/stage313/NOTES.md, written 22 Dec 12:21, before any code or run): one CPU job, saved
# codes only, nothing is trained. The split with the fair cut, the maps, the grain, stage 309's gap, the memorising, the
# reads of FreeSurfer's table, the curves and gate T. Inside Run:ai, once the twelve runs are done:
#   bash out/burden_feasibility_20261102/stage313/score/job_score.sh
# Writes adni/stage313/score/ (group results only); refuses if a result or log holds a subject ID, or if maps.npz holds
# anything but numeric volumes. The scorer sits in score/, away from stage313/warm.py, which older modules would import.
# Stage 311's job_s311.sh and stage 309's job_s309.sh, adapted. The S313_ settings are for the trial on made-up codes only.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
export D=out/burden_feasibility_20261102
export A=$D/adni
export O=$A/stage313/score
mkdir -p "$O/logs" "$O/parts"
trap 'c=$?; echo "$(date "+%F %T") $(hostname) exit $c" >> "$O/logs/exits.txt"' EXIT
[ ! -e "$O/score.json" ] || { echo "REFUSED: $O/score.json already exists"; exit 2; }
check() { # FILE SHA
    [ "$(sha256sum "$1" | cut -c1-12)" = "$2" ] || { echo "REFUSED: $1 is not the checked $2"; exit 2; }
}
#PINS
check $D/stage313/score/score313.py 4f568fbe1ca5
check $D/stage313/score/split313.py f86b8565dc58
check $D/stage313/score/stop313.py 490fb94a02f9
check $D/residual.py a77c6515dc4f
check $D/stage187/added_value.py 87aa5e98256d
check $D/stage187/adni_anchors.py da8b2c4ebbc8
check $D/stage187/adni_audit.py c9dd99300fd3
check $D/stage187/adni_confounding.py d63605f56b51
check $D/stage187/biomarker_graph.py b1cf8e46d59c
check $D/stage187/both_views.py e936a4107855
check $D/stage187/code_to_code.py 161ddf192cb7
check $D/stage187/leftover_tests.py 51b4f2e4ca55
check $D/stage187/measure_names.json f77dc4947c20
check $D/stage187/more_labels.py d340517cffae
check $D/stage187/name_content.py fcbf9d40fcc7
check $D/stage187/new_labels.py 44c450facc6a
check $D/stage187/own_parts.py 11daf0021267
check $D/stage187/recross.py 857090ee660a
check $D/stage187/shared_measures.py bc51d9a6b49d
check $D/stage187/swap_tests.py e37c6a4771c6
check $D/stage187/verify.py 2a21e3adeca0
check $D/stage187/width.py ffd8cc89842d
check $D/stage208/subfields208.py 107333f0ee06
check $D/stage222/memorisation.py ae0cecd5ed06
check $D/stage222/seed_stability.py daf32adad324
check $D/stage251/score251.py ed7f0c2d2c2e
check $D/stage260/score260.py 1b4d75bfdf3e
check $D/stage260/seeds260.py 480c0515735c
check $D/stage281/core281.py f670bf5e227f
check $D/stage281/score281.py 89e58ef37959
check $D/stage287/core287.py 7cfb65dc6445
check $D/stage287/score287.py df5dea72d0c0
check $D/stage290/score290.py b42814d389d1
check $D/stage291/paired_inputs.py fe4303e6d76e
check $D/stage291/score291.py 88d230a9a56a
check $D/stage304/quick/both304.py 584935bd9093
check $D/stage309/score309.py 35e5ebad4f0c
check $D/stage311/score311.py 64412dd4fdd7
check $D/stage311/split311.py 140fbe7bbb6f
check $D/stage90/panel_check.py 92e7c6423f08
check $D/stage90/pool_check.py 2f8b736fe7ea
#END PINS
for t in P1 R256 R128 R64; do for s in 42 1 2; do
    [ -e "$A/stage313/DONE_${t}_s$s" ] || { echo "REFUSED: ${t}_s$s is not done"; exit 2; }
done; done
SHIM=out/regional_pilot_20261028/shim
MAIN=$D/stage313/score:$D/stage311:$D/stage309:$D/stage304/quick:$D/stage291:$D/stage287:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D:$SHIM:.:$D/stage222
# stage 290's memorising takes memorisation.py from stage222, the rest take stage187's: two orders
MEM=$D/stage313/score:$D/stage311:$D/stage260:$D/stage222:$D/stage251:$D/stage187:$D/stage90:$D:$D/stage290:$SHIM:.
export MAIN MEM PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1
export RUN_WITH=${S313_RUN:-$D/stage313/score/score313.py}
echo "$(date '+%F %T') stage 313 scoring on $(hostname), $(nproc) CPUs"
PYTHONPATH=$MAIN python - <<'PY'
import importlib

want = {"score313": "score", "split313": "score", "stop313": "score", "score311": "stage311", "split311": "stage311", "score309": "stage309", "both304": "quick",
        "core287": "stage287", "score287": "stage287", "seed_stability": "stage222", "score291": "stage291", "score281": "stage281", "core281": "stage281",
        "score260": "stage260", "adni_anchors": "stage187", "own_parts": "stage187", "shared_measures": "stage187", "swap_tests": "stage187", "code_to_code": "stage187"}
for m, d in want.items():
    f = importlib.import_module(m).__file__
    assert f.split("/")[-2] == d, (m, f)
print("modules from", sorted(set(want.values())))
PY
PYTHONPATH=$MEM python -c "
import score290, seeds260, memorisation
assert score290.__file__.split('/')[-2] == 'stage290' and seeds260.__file__.split('/')[-2] == 'stage260' and memorisation.__file__.split('/')[-2] == 'stage222'
print('memorising from stages 290, 260 and 222')"
# The cluster may take the job's place away at any time and start it again (22 Dec: it did so to another job three times in 41 minutes).
# So a finished part leaves a mark with the code's checksum, and is not done again.
CODE=$(cd $D/stage313/score && cat score313.py split313.py stop313.py | sha256sum | cut -c1-12)
export CODE
one() { # NAME THREADS PATH_ORDER ARGS...
    local name=$1 threads=$2 order=$3 t0 mark="$O/parts/.done_$1"; shift 3; t0=$(date +%s)
    if [ "$name" != join ] && [ "$(cat "$mark" 2> /dev/null)" = "$CODE" ]; then echo "$(date '+%F %T') $name was done before the job was moved"; return 0; fi
    OMP_NUM_THREADS=$threads OPENBLAS_NUM_THREADS=$threads MKL_NUM_THREADS=$threads THREADS=$threads PYTHONPATH=${!order} \
        python "$RUN_WITH" "$@" --adni "$A" --bank "$A/bank_n4_192" --bank2 "$A/bank_n4_96" \
        --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" --manifest "$A/bank_n4_64/manifest.csv" \
        --demographics "$A/stage112b/demographics.csv" --apoe "$A/stage112b/apoe.csv" --plasma "$A/stage115/upenn_plasma.csv" \
        --mmse "$A/stage115/mmse.csv" --tables146 "$A/stage146/tables" --tables173 "$A/stage173/tables" \
        --ashs "$A/stage208/tables/ADNI_PICSLASHS_14Dec2026.csv" > "$O/logs/$name.log" 2>&1 \
        || { echo "$(date '+%F %T') FAILED $name"; return 1; }
    echo "$CODE" > "$mark"
    echo "$(date '+%F %T') $name done in $(( $(date +%s) - t0 )) s"
}
export -f one
failed=0
T=${S313_THREADS:-4}
one curves 1 MAIN curves "$O/parts/curves.json" || failed=1
# the split and the maps beside the other reads; a part that fails does not stop the rest
one split 2 MAIN split "$O/parts/split.json" --maps "$O/maps.npz" --processes "${S313_PROCS:-8}" --threads "${S313_SCAN_THREADS:-12}" --crop "${S313_CROP:-64}" &
split=$!
{
    echo "gap $T MAIN gap $O/parts/gap.json"
    echo "memory $T MEM memory $O/parts/memory.json"
    for k in R1 P1 Rstop P1t R256 R128 R64 A1; do for h in both T1 FLAIR average; do
        echo "read_${k}_$h $T MAIN read $O/parts/read_${k}_$h.npz --kind $k --how $h"
    done; done
} | xargs -P "${S313_PAR:-4}" -L 1 bash -c 'one "$@"' _ || failed=1
wait "$split" || failed=1
[ "$failed" = 0 ] || { echo "a part failed: see the logs"; exit 1; }
one join 2 MAIN join "$O/score.json" --parts "$O/parts" || { echo "the parts were not joined"; exit 1; }
n=$(cat "$O/score.json" "$O"/parts/*.json "$O"/logs/*.log | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true)
[ "$n" = 0 ] || { rm -f "$O/score.json"; echo "REFUSED: the outputs hold a subject ID ($n lines)"; exit 3; }
python - "$O/maps.npz" <<'PY' || { echo "REFUSED: maps.npz holds something other than numeric volumes"; exit 3; }
import sys

import numpy as np

with np.load(sys.argv[1], allow_pickle=False) as d:
    for k in d.files:
        assert d[k].dtype in (np.float16, np.bool_) and d[k].ndim == 3 and len(set(d[k].shape)) == 1, (k, d[k].shape)
    print(f"maps.npz: {len(d.files)} volumes, all numeric")
PY
echo "$(date '+%F %T') stage 313 scoring DONE"

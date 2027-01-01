#!/bin/bash
# The parcel model read with its T1 and FLAIR codes averaged (averaged371.py). ONE CPU job, saved codes only. Both checks come first; the averaged code is not read unless they pass. Always exits 0 (a non-zero
# exit makes Run:ai start the pod again); the last line says how it ended. Writes adni/stage371avg/. Written by make_job.py.
set -uo pipefail
cd "$(dirname "$0")/../../../.." || exit 0
export D=out/burden_feasibility_20261102
export A=$D/adni O=$D/adni/stage371avg H=$D/stage371/averaged
stop() { echo "$(date '+%F %T') AVERAGED FAILED: $*"; exit 0; }
check() { [ "$(sha256sum "$1" 2> /dev/null | cut -c1-12)" = "$2" ] || stop "$1 is not the checked $2"; }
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
check $A/bank_n4_64/manifest.csv 23f7a76184c5
check $A/stage105/anchors.csv 9b483b2b54c1
check $A/stage138/freesurfer.csv c121d1fd11f4
check $A/stage330/joined/F16_s42.npz 8e14e1679c13
check $A/stage330/joined/F16_s1.npz 728fb4f9e34c
check $A/stage330/joined/F16_s2.npz 7fa6fdb5dec1
check $A/stage290/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_aeenc5_scanonly_s42_step16k.npz 8692c5af8675
check $A/stage290/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_aeenc5_scanonly_s1_step10k.npz 2a2a2f66e123
check $A/stage290/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_aeenc5_scanonly_s2_step12k.npz 3a5f6d91ff55
check $A/stage313/score/parts/read_R1_average.npz cf39f1ad41b6
check $A/stage313/score/parts/read_R1_both.npz 90ff7b64fd89
check $A/stage313/score/parts/read_P1t_both.npz 6c36261c081a
check $H/averaged371.py 1855e870393e
check $H/parcel_rows.py c6f54777f240
export PYTHONPATH=$D/stage313/score:$D/stage311:$D/stage309:$D/stage304/quick:$D/stage291:$D/stage287:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 THREADS=4 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1
echo "$(date '+%F %T') averaged parcel codes, on $(hostname)"
python - <<'END' || stop "a module comes from another place"
import importlib

for m, d in {"score313": "score", "split311": "stage311", "both304": "quick", "core281": "stage281", "score260": "stage260", "adni_anchors": "stage187", "own_parts": "stage187", "code_to_code": "stage187"}.items():
    f = importlib.import_module(m).__file__
    assert f.split("/")[-2] == d, (m, f)
END
mkdir -p "$O/logs"
one() { # KIND HOW: written whole or not at all; kept if it is there
    local f=read_$1_$2.npz
    [ -s "$O/$f" ] && return 0
    python "$H/averaged371.py" read "$1" "$2" "$O/tmp_$f" --adni "$A" --bank2 "$A/bank_n4_96" --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" --manifest "$A/bank_n4_64/manifest.csv" \
        --demographics "$A/stage112b/demographics.csv" --apoe "$A/stage112b/apoe.csv" --plasma "$A/stage115/upenn_plasma.csv" --mmse "$A/stage115/mmse.csv" --tables146 "$A/stage146/tables" \
        --tables173 "$A/stage173/tables" --ashs "$A/stage208/tables/ADNI_PICSLASHS_14Dec2026.csv" > "$O/logs/read_$1_$2.log" 2>&1 && mv "$O/tmp_$f" "$O/$f"
}
one R1 average & p=$!
one F16 both || { wait; stop "reading F16 side by side: $(tail -n 1 "$O/logs/read_F16_both.log" | cut -c1-200)"; }
wait $p || stop "reading R1 averaged: $(tail -n 1 "$O/logs/read_R1_average.log" | cut -c1-200)"
python "$H/averaged371.py" check "$O" --adni "$A" 2>&1 | tee "$O/logs/check.log"
[ "${PIPESTATUS[0]}" = 0 ] || stop "a check fails; the averaged code was not read"
echo "$(date '+%F %T') both checks pass"
one F16 average || stop "reading F16 averaged: $(tail -n 1 "$O/logs/read_F16_average.log" | cut -c1-200)"
python "$H/parcel_rows.py" "$A/stage313/score/parts" "$O" > "$O/rows_averaged.txt" 2> "$O/logs/rows.log" || stop "rows: $(tail -n 1 "$O/logs/rows.log" | cut -c1-200)"
n=$(cat "$O"/rows_averaged.txt "$O"/logs/*.log | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true)
[ "$n" = 0 ] || stop "the outputs hold a subject ID ($n lines)"
sha256sum "$O/rows_averaged.txt"
echo "$(date '+%F %T') AVERAGED DONE"

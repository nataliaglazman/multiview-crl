#!/bin/bash
# Stage 347 part B (rules: causal/stage347/NOTES.md): how the bias left on ADNI changes with the code's width, 512 to 8 units, on the saved 2 mm codes of stage 288.
# One CPU job, nothing trained. Writes adni/stage347/: group results only; it refuses to finish if an output holds a subject ID. Always exits 0, because a non-zero
# exit makes Run:ai start the pod again; the last line says how it ended. A pod that is started again keeps the parts that are done. Made by make_job.py from stage 328's job.
#   bash out/burden_feasibility_20261102/stage347/job_s347.sh
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
export D=out/burden_feasibility_20261102
export A=$D/adni O=$D/adni/stage347
export T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
stop() { echo "$(date '+%F %T') WIDTH TEST FAILED: $*"; exit 0; }
check() { # FILE SHA
    [ "$(sha256sum "$1" 2> /dev/null | cut -c1-12)" = "$2" ] || stop "$1 is not the checked $2"
}
check $D/stage347/widths347.py 7e7ba186f5f8
check $D/stage347/codes347.json 53c7ed960ccb
check $D/stage328/pairs328.py 386e21a22dca
check $D/stage328/codes328.json 1707afa15d5f
check $D/stage328/sets328.json f2f050b216f6
check $D/stage323/codes323.py 50e7d3a457ff
check $D/stage323/ways323.py ea50b8780fe6
check $D/stage318/why318.py 35f93aa4ae4f
check $D/stage318/check318.py a7fa03d81427
check $D/stage318/bias318.py eb2d752aa960
check $D/stage305/score305.py 2eef42049537
check $D/stage304/quick/both304.py 584935bd9093
check $D/stage304/quick/bias304.py cc98d4b877ca
check $D/stage304/quick/measures.json f6a3ac45b780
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
check $D/bank.py 36221d298b6e
check $D/warm.py 69506dc92387
check $D/own_directions.py 7cc3ba0df049
check $D/stage90/chart_check.py 978d7496f9c3
check $D/compress_code.py a3d8aa6cd998
check $D/holds.py a81934a9648d
check $D/detector.py aefba144856e
check $D/code_audit.py c969414df558
check $D/batch_price.py ead7857f3630
check $D/stage187/diagnosis.py f8d68219d7dd
# the 512-unit codes' bias, saved by stages 323 and 328
check $A/stage323c/parts/best_T1_R_0_0of6.npz af0fd5384769
check $A/stage323c/parts/best_T1_R_0_1of6.npz 86747b9b2c57
check $A/stage323c/parts/best_T1_R_0_2of6.npz 003c5f382179
check $A/stage323c/parts/best_T1_R_0_3of6.npz 8eac12369cae
check $A/stage323c/parts/best_T1_R_0_4of6.npz 318ed8b88aec
check $A/stage323c/parts/best_T1_R_0_5of6.npz 2cb6fcbf74bb
check $A/stage323c/parts/best_T1_A_0of6.npz bf2ce338ba69
check $A/stage323c/parts/best_T1_A_1of6.npz cd0cb203a6dd
check $A/stage323c/parts/best_T1_A_2of6.npz e965ca0113d4
check $A/stage323c/parts/best_T1_A_3of6.npz 2ce44cb2be87
check $A/stage323c/parts/best_T1_A_4of6.npz 2300630dee51
check $A/stage323c/parts/best_T1_A_5of6.npz c044aea79938
check $A/stage323c/parts/best_FLAIR_R_0_0of6.npz 463862533095
check $A/stage323c/parts/best_FLAIR_R_0_1of6.npz 6c522cc9988e
check $A/stage323c/parts/best_FLAIR_R_0_2of6.npz 53d57b27a6d2
check $A/stage323c/parts/best_FLAIR_R_0_3of6.npz 94be922f8c36
check $A/stage323c/parts/best_FLAIR_R_0_4of6.npz 3eaa62b9cd6e
check $A/stage323c/parts/best_FLAIR_R_0_5of6.npz 31c53670bbc4
check $A/stage323c/parts/best_FLAIR_A_0of6.npz cef0e783916f
check $A/stage323c/parts/best_FLAIR_A_1of6.npz 8de4c074f66e
check $A/stage323c/parts/best_FLAIR_A_2of6.npz 2c34ef2ff74c
check $A/stage323c/parts/best_FLAIR_A_3of6.npz 7113394df72f
check $A/stage323c/parts/best_FLAIR_A_4of6.npz c968d36b5cce
check $A/stage323c/parts/best_FLAIR_A_5of6.npz 22096a659af4
check $A/stage323/parts/best_both_R_0_0of6.npz 5b280765abff
check $A/stage323/parts/best_both_R_0_1of6.npz 2169112807db
check $A/stage323/parts/best_both_R_0_2of6.npz 6ce6306f7a72
check $A/stage323/parts/best_both_R_0_3of6.npz b9ebb7cf03ec
check $A/stage323/parts/best_both_R_0_4of6.npz 72ee20b8ffb4
check $A/stage323/parts/best_both_R_0_5of6.npz 085325e6962f
check $A/stage323b/parts/best_both_A_0of6.npz 19a04b6be8b0
check $A/stage323b/parts/best_both_A_1of6.npz 899bff4b9884
check $A/stage323b/parts/best_both_A_2of6.npz 50665f2c7967
check $A/stage323b/parts/best_both_A_3of6.npz 82ef9b45faed
check $A/stage323b/parts/best_both_A_4of6.npz 604a93e4cdf7
check $A/stage323b/parts/best_both_A_5of6.npz 7a67951274cc
check $A/stage328/parts/bias_Rstop_average_0of6.npz 0c06293b54ef
check $A/stage328/parts/bias_Rstop_average_1of6.npz 1375486fbb86
check $A/stage328/parts/bias_Rstop_average_2of6.npz 3c6d5eae2a6d
check $A/stage328/parts/bias_Rstop_average_3of6.npz 545e1cc8722d
check $A/stage328/parts/bias_Rstop_average_4of6.npz 2d1c1b5b73c7
check $A/stage328/parts/bias_Rstop_average_5of6.npz eb2cd1aaff82
# the people and their measures
check $A/stage105/anchors.csv 9b483b2b54c1
check $A/stage138/freesurfer.csv c121d1fd11f4
check $A/bank_n4_64/manifest.csv 23f7a76184c5
export PYTHONPATH=$D/stage347:$D/stage328:$D/stage323:$D/stage318:$D/stage305:$D/stage304/quick:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 THREADS=4 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1
echo "$(date '+%F %T') stage 347 width test on $(hostname)"
python - <<'END' || stop "a module comes from another place"
import importlib

want = {"widths347": "stage347", "pairs328": "stage328", "codes323": "stage323", "ways323": "stage323", "why318": "stage318", "check318": "stage318", "bias318": "stage318", "score305": "stage305", "both304": "quick", "bias304": "quick", "score281": "stage281", "core281": "stage281", "score260": "stage260",
        "score251": "stage251", "subfields208": "stage208", "panel_check": "stage90", "chart_check": "stage90", "pool_check": "stage90", "residual": "burden_feasibility_20261102", "diagnosis": "stage187"}
want.update({m: "burden_feasibility_20261102" for m in ("bank", "batch_price", "code_audit", "compress_code", "detector", "holds", "own_directions", "warm")})
want.update({m: "stage187" for m in ("adni_anchors", "added_value", "code_to_code", "biomarker_graph", "more_labels", "adni_confounding", "own_parts", "shared_measures",
                                     "adni_audit", "new_labels", "swap_tests", "width", "recross", "leftover_tests", "name_content", "both_views", "verify")})
for m, d in want.items():
    f = importlib.import_module(m).__file__
    assert f.split("/")[-2] == d, (m, f)
print("modules from", sorted(set(want.values())))
END
python "$D/stage347/widths347.py" files --adni "$A" || stop "a code file is not the named one"
mkdir -p "$O/logs" "$O/parts"
one() { # KIND HOW CHUNK: written whole or not at all; kept if it is there
    f=$1_$2_${3/\//of}
    [ -s "$O/parts/$f.npz" ] && return 0
    python "$D/stage347/widths347.py" bias "$T/$f.npz" --kind "$1" --how "$2" --chunk "$3" \
        --measures "$D/stage304/quick/measures.json" --adni "$A" --bank2 "$A/bank_n4_96" \
        --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" --manifest "$A/bank_n4_64/manifest.csv" \
        --demographics "$A/stage112b/demographics.csv" --apoe "$A/stage112b/apoe.csv" \
        --plasma "$A/stage115/upenn_plasma.csv" --mmse "$A/stage115/mmse.csv" --tables146 "$A/stage146/tables" \
        --tables173 "$A/stage173/tables" --ashs "$A/stage208/tables/ADNI_PICSLASHS_14Dec2026.csv" \
        > "$O/logs/$f.log" 2>&1 && cp "$T/$f.npz" "$O/parts/.$f.$(hostname)" && mv "$O/parts/.$f.$(hostname)" "$O/parts/$f.npz"
}
export -f one
parts() { python "$D/stage347/widths347.py" list; } # KIND HOW CHUNK
[ "$(parts | wc -l)" = 318 ] || stop "the list of parts"
parts | xargs -P 8 -L 1 bash -c 'one "$@"' _ || stop "a part failed: $(tail -q -n 1 "$O"/logs/*.log | grep -v '^PART' | head -n 2 | cut -c1-160 | tr '\n' ' ')"
echo "$(date '+%F %T') every part is done"
python "$D/stage347/widths347.py" join "$O/result.json" --parts "$O/parts" --measures "$D/stage304/quick/measures.json" --adni "$A" \
    > "$O/logs/join.log" 2>&1 || stop "join: $(tail -n 1 "$O/logs/join.log" | cut -c1-200)"
n=$(cat "$O/result.json" "$O"/logs/*.log | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true)
[ "$n" = 0 ] || stop "the outputs hold a subject ID ($n lines)"
python "$D/stage347/widths347.py" rule "$O/result.json" --out "$O/rule.txt" || stop "rule"
echo "$(date '+%F %T') WIDTH TEST DONE"

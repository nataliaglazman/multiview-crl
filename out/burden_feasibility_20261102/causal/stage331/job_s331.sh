#!/bin/bash
# Stage 331: on real scans, which learned code gives the better causal graph? (rules: causal/stage331/NOTES.md). One CPU job, nothing trained. Writes adni/stage331/:
# group results only; it refuses to finish if an output holds a subject ID. Always exits 0, because a non-zero exit makes Run:ai start the pod again; the last line
# says how it ended. A pod that is started again keeps the parts that are done.
#   bash out/burden_feasibility_20261102/stage331/job_s331.sh
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
export D=out/burden_feasibility_20261102
export A=$D/adni O=$D/adni/stage331
export T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
stop() { echo "$(date '+%F %T') GRAPH TEST FAILED: $*"; exit 0; }
check() { # FILE SHA
    [ "$(sha256sum "$1" 2> /dev/null | cut -c1-12)" = "$2" ] || stop "$1 is not the checked $2"
}
check $D/stage331/pc331.py 4fc3b20ba72f
check $D/stage331/graph331.py 7626005d9ff5
check $D/stage331/check331.py f563e5b7d1c2
check $D/stage323/codes323.py 50e7d3a457ff
check $D/stage323/ways323.py ea50b8780fe6
check $D/stage318/why318.py 35f93aa4ae4f
check $D/stage318/check318.py a7fa03d81427
check $D/stage318/bias318.py eb2d752aa960
check $D/stage305/score305.py 2eef42049537
check $D/stage304/quick/both304.py 584935bd9093
check $D/stage304/quick/bias304.py cc98d4b877ca
check $D/stage281/score281.py 89e58ef37959
check $D/stage281/core281.py f670bf5e227f
check $D/stage260/score260.py 1b4d75bfdf3e
check $D/stage251/score251.py ed7f0c2d2c2e
check $D/stage208/subfields208.py 107333f0ee06
check $D/stage90/panel_check.py 92e7c6423f08
check $D/stage90/pool_check.py 2f8b736fe7ea
check $D/stage90/chart_check.py 978d7496f9c3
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
check $D/stage187/diagnosis.py f8d68219d7dd
check $D/stage187/measure_names.json f77dc4947c20
check $D/bank.py 36221d298b6e
check $D/warm.py 69506dc92387
check $D/own_directions.py 7cc3ba0df049
check $D/compress_code.py a3d8aa6cd998
check $D/holds.py a81934a9648d
check $D/detector.py aefba144856e
check $D/code_audit.py c969414df558
check $D/batch_price.py ead7857f3630
# the simulated table and the graph's scorer, and causal-learn (stage 115's copy)
check eval/causal/tabular_scm.py 47f552f1880c
check eval/causal/tabular_discovery.py 0b0a034587e9
check eval/causal/latent_causal_discovery.py f32003e50618
check eval/causal/run_causal_recovery.py 5bfb00983f16
check $A/stage115/vendor/causallearn/search/ConstraintBased/PC.py c2f4736f4c2f
check $A/stage115/vendor/causallearn/utils/PCUtils/SkeletonDiscovery.py ef41baac36a2
check $A/stage115/vendor/causallearn/utils/cit.py 0d3db1108398
# the codes: contrastive, autoencoder, regions, plain components
check $A/stage272/exports_ckpt/adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_s42_step8k.npz 29212ee9aaf6
check $A/stage272/exports_ckpt/adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_s1_step16k.npz 0dd3c0132ad9
check $A/stage272/exports_ckpt/adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_s2_step8k.npz 2de3e93819fb
check $A/stage175/ae96_u512_s42/trained.npz 544636a3c0c4
check $A/stage175/ae96_u512_s1/trained.npz e212156cb35d
check $A/stage175/ae96_u512_s2/trained.npz fb9305529f80
check $A/stage305/joined/R512_s42.npz f029bdc77ad7
check $A/stage305/joined/R512_s1.npz 09cadd78472d
check $A/stage305/joined/R512_s2.npz 07a93aa4d33b
check $A/stage317/codes/W512_s0.npz d9505d826a28
check $A/stage317/codes/P32_s0.npz 598e9bc3ba63
check $A/stage317/codes/image_s0.npz b136692b7a7d
# the saved reads that gate 2 compares with
check $A/stage304/quick/result.json 5963abfdbfa4
check $A/stage323/parts/best_both_R_0_0of6.npz 5b280765abff
check $A/stage323/parts/best_both_R_0_1of6.npz 2169112807db
check $A/stage323/parts/best_both_R_0_2of6.npz 6ce6306f7a72
check $A/stage323/parts/best_both_R_0_3of6.npz b9ebb7cf03ec
check $A/stage323/parts/best_both_R_0_4of6.npz 72ee20b8ffb4
check $A/stage323/parts/best_both_R_0_5of6.npz 085325e6962f
check $A/stage323/parts/best_both_E_0_0of6.npz 81d8db701d48
check $A/stage323/parts/best_both_E_0_1of6.npz 5defdb3f5067
check $A/stage323/parts/best_both_E_0_2of6.npz 8e43144a4dd9
check $A/stage323/parts/best_both_E_0_3of6.npz 73a53c0f8716
check $A/stage323/parts/best_both_E_0_4of6.npz b0b8e733206b
check $A/stage323/parts/best_both_E_0_5of6.npz 36d3fdf54ca1
# the people and their measures
check $A/stage105/anchors.csv 9b483b2b54c1
check $A/stage138/freesurfer.csv c121d1fd11f4
check $A/bank_n4_64/manifest.csv 23f7a76184c5
export PYTHONPATH=$D/stage331:$D/stage323:$D/stage318:$D/stage305:$D/stage304/quick:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D:out/regional_pilot_20261028/shim:.:$A/stage115/vendor
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 THREADS=2 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1
echo "$(date '+%F %T') stage 331 graph test on $(hostname)"
python - <<'END' || stop "a module comes from another place"
import importlib

want = {"pc331": "stage331", "graph331": "stage331", "check331": "stage331", "codes323": "stage323", "ways323": "stage323", "why318": "stage318", "check318": "stage318", "bias318": "stage318", "score305": "stage305",
        "both304": "quick", "bias304": "quick", "score281": "stage281", "core281": "stage281", "score260": "stage260", "score251": "stage251", "subfields208": "stage208", "panel_check": "stage90", "chart_check": "stage90",
        "pool_check": "stage90", "residual": "burden_feasibility_20261102", "eval.causal.tabular_scm": "causal", "eval.causal.tabular_discovery": "causal", "causallearn": "causallearn"}
want.update({m: "burden_feasibility_20261102" for m in ("bank", "batch_price", "code_audit", "compress_code", "detector", "holds", "own_directions", "warm")})
want.update({m: "stage187" for m in ("adni_anchors", "added_value", "code_to_code", "biomarker_graph", "more_labels", "adni_confounding", "own_parts", "shared_measures", "diagnosis",
                                     "adni_audit", "new_labels", "swap_tests", "width", "recross", "leftover_tests", "name_content", "both_views", "verify")})
for m, d in want.items():
    f = importlib.import_module(m).__file__
    assert f.split("/")[-2] == d, (m, f)
print("modules from", sorted(set(want.values())))
END
mkdir -p "$O/logs" "$O/parts"
flags() {
    echo --adni "$A" --bank2 "$A/bank_n4_96" --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" --manifest "$A/bank_n4_64/manifest.csv" \
        --demographics "$A/stage112b/demographics.csv" --apoe "$A/stage112b/apoe.csv" --plasma "$A/stage115/upenn_plasma.csv" --mmse "$A/stage115/mmse.csv" \
        --tables146 "$A/stage146/tables" --tables173 "$A/stage173/tables" --ashs "$A/stage208/tables/ADNI_PICSLASHS_14Dec2026.csv"
}
one() { # HOW CODE: written whole or not at all; kept if it is there
    f=$1_$2
    [ -s "$O/parts/$f.npz" ] && return 0
    python "$D/stage331/graph331.py" part "$T/$f.npz" --how "$1" --code "$2" $(flags) > "$O/logs/$f.log" 2>&1 \
        && cp "$T/$f.npz" "$O/parts/.$f.$(hostname)" && mv "$O/parts/.$f.$(hostname)" "$O/parts/$f.npz"
}
export -f one flags
parts() { python "$D/stage331/graph331.py" list; } # HOW CODE
[ "$(parts | grep -c ' ')" = 26 ] || stop "the list of parts"
parts | xargs -P 14 -L 1 bash -c 'one "$@"' _ || stop "a part failed: $(tail -q -n 1 "$O"/logs/*.log | grep -v '^PART' | head -n 2 | cut -c1-160 | tr '\n' ' ')"
echo "$(date '+%F %T') every part is done"
python "$D/stage331/graph331.py" join "$O/result.json" --parts "$O/parts" --saved304 "$A/stage304/quick/result.json" --saved323 "$A/stage323/parts" \
    > "$O/logs/join.log" 2>&1 || stop "join: $(tail -n 1 "$O/logs/join.log" | cut -c1-200)"
python "$D/stage331/check331.py" again "$O/again.json" --result "$O/result.json" --procs 14 $(flags) > "$O/logs/again.log" 2>&1 || stop "again: $(tail -n 1 "$O/logs/again.log" | cut -c1-200)"
n=$(cat "$O"/*.json "$O"/logs/*.log | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true)
[ "$n" = 0 ] || stop "the outputs hold a subject ID ($n lines)"
python "$D/stage331/graph331.py" rule "$O/result.json" --again "$O/again.json" --text "$O/rule.txt" || stop "rule"
echo "$(date '+%F %T') GRAPH TEST DONE"

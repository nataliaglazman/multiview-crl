#!/bin/bash
# Stage 350 (rules: causal/stage350/NOTES.md): one CPU job, nothing trained; written by make_job.py. Joins the sixteen networks, reads them beside ER and R_stop, then the
# bias and graph tests. Writes adni/stage350/ (mock: adni/stage350/mock/): group results only; it refuses to finish if an output holds a subject ID. Always exits 0, because
# a non-zero exit makes Run:ai start the pod again; the last line says how it ended. A pod that is started again keeps the parts that are done.
#   bash out/burden_feasibility_20261102/stage350/job_score.sh mock|real
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
export D=out/burden_feasibility_20261102
export A=$D/adni H=$D/stage350
stop() { echo "$(date '+%F %T') SCORING FAILED: $*"; exit 0; }
case "${1:-}" in mock) export O=$A/stage350/mock; mock=--mock ;; real) export O=$A/stage350; mock="" ;; *) stop "say mock or real" ;; esac
export T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
check() { # FILE SHA
    [ "$(sha256sum "$1" 2> /dev/null | cut -c1-12)" = "$2" ] || stop "$1 is not the checked $2"
}
check $A/bank_n4_64/manifest.csv 23f7a76184c5
check $A/stage105/anchors.csv 9b483b2b54c1
check $A/stage115/vendor/causallearn/search/ConstraintBased/PC.py c2f4736f4c2f
check $A/stage115/vendor/causallearn/utils/PCUtils/SkeletonDiscovery.py ef41baac36a2
check $A/stage115/vendor/causallearn/utils/cit.py 0d3db1108398
check $A/stage138/freesurfer.csv c121d1fd11f4
check $A/stage272/exports_ckpt/adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_s1_step16k.npz 0dd3c0132ad9
check $A/stage272/exports_ckpt/adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_s2_step8k.npz 2de3e93819fb
check $A/stage272/exports_ckpt/adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_s42_step8k.npz 29212ee9aaf6
check $A/stage304/quick/result.json 5963abfdbfa4
check $A/stage305/joined/R512_s1.npz 09cadd78472d
check $A/stage305/joined/R512_s2.npz 07a93aa4d33b
check $A/stage305/joined/R512_s42.npz f029bdc77ad7
check $A/stage317/codes/image_s0.npz b136692b7a7d
check $A/stage323/parts/best_both_E_0_0of6.npz 81d8db701d48
check $A/stage323/parts/best_both_E_0_1of6.npz 5defdb3f5067
check $A/stage323/parts/best_both_E_0_2of6.npz 8e43144a4dd9
check $A/stage323/parts/best_both_E_0_3of6.npz 73a53c0f8716
check $A/stage323/parts/best_both_E_0_4of6.npz b0b8e733206b
check $A/stage323/parts/best_both_E_0_5of6.npz 36d3fdf54ca1
check $A/stage323/parts/best_both_R_0_0of6.npz 5b280765abff
check $A/stage323/parts/best_both_R_0_1of6.npz 2169112807db
check $A/stage323/parts/best_both_R_0_2of6.npz 6ce6306f7a72
check $A/stage323/parts/best_both_R_0_3of6.npz b9ebb7cf03ec
check $A/stage323/parts/best_both_R_0_4of6.npz 72ee20b8ffb4
check $A/stage323/parts/best_both_R_0_5of6.npz 085325e6962f
check $A/stage323c/parts/best_FLAIR_E_0_0of6.npz e76286086671
check $A/stage323c/parts/best_FLAIR_E_0_1of6.npz 9b4f8c48e7e2
check $A/stage323c/parts/best_FLAIR_E_0_2of6.npz b84bc6e4153f
check $A/stage323c/parts/best_FLAIR_E_0_3of6.npz 3f9ad830e628
check $A/stage323c/parts/best_FLAIR_E_0_4of6.npz c7bd67c2c51b
check $A/stage323c/parts/best_FLAIR_E_0_5of6.npz 67251b0ef0f2
check $A/stage323c/parts/best_FLAIR_R_0_0of6.npz 463862533095
check $A/stage323c/parts/best_FLAIR_R_0_1of6.npz 6c522cc9988e
check $A/stage323c/parts/best_FLAIR_R_0_2of6.npz 53d57b27a6d2
check $A/stage323c/parts/best_FLAIR_R_0_3of6.npz 94be922f8c36
check $A/stage323c/parts/best_FLAIR_R_0_4of6.npz 3eaa62b9cd6e
check $A/stage323c/parts/best_FLAIR_R_0_5of6.npz 31c53670bbc4
check $A/stage323c/parts/best_T1_E_0_0of6.npz 08ecc16cc9e3
check $A/stage323c/parts/best_T1_E_0_1of6.npz bae8bc5e168b
check $A/stage323c/parts/best_T1_E_0_2of6.npz ec43bec7806a
check $A/stage323c/parts/best_T1_E_0_3of6.npz e841ad98f7fb
check $A/stage323c/parts/best_T1_E_0_4of6.npz dfd75f881542
check $A/stage323c/parts/best_T1_E_0_5of6.npz 84687274ed97
check $A/stage323c/parts/best_T1_R_0_0of6.npz af0fd5384769
check $A/stage323c/parts/best_T1_R_0_1of6.npz 86747b9b2c57
check $A/stage323c/parts/best_T1_R_0_2of6.npz 003c5f382179
check $A/stage323c/parts/best_T1_R_0_3of6.npz 8eac12369cae
check $A/stage323c/parts/best_T1_R_0_4of6.npz 318ed8b88aec
check $A/stage323c/parts/best_T1_R_0_5of6.npz 2cb6fcbf74bb
check $D/bank.py 36221d298b6e
check $D/batch_price.py ead7857f3630
check $D/code_audit.py c969414df558
check $D/compress_code.py a3d8aa6cd998
check $D/detector.py aefba144856e
check $D/holds.py a81934a9648d
check $D/own_directions.py 7cc3ba0df049
check $D/residual.py a77c6515dc4f
check $D/stage187/added_value.py 87aa5e98256d
check $D/stage187/adni_anchors.py da8b2c4ebbc8
check $D/stage187/adni_audit.py c9dd99300fd3
check $D/stage187/adni_confounding.py d63605f56b51
check $D/stage187/biomarker_graph.py b1cf8e46d59c
check $D/stage187/both_views.py e936a4107855
check $D/stage187/code_to_code.py 161ddf192cb7
check $D/stage187/diagnosis.py f8d68219d7dd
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
check $D/stage251/score251.py ed7f0c2d2c2e
check $D/stage260/score260.py 1b4d75bfdf3e
check $D/stage260/seeds260.py 480c0515735c
check $D/stage281/core281.py f670bf5e227f
check $D/stage281/score281.py 89e58ef37959
check $D/stage288/score288.py ad4a01d71ae4
check $D/stage304/quick/bias304.py cc98d4b877ca
check $D/stage304/quick/both304.py 584935bd9093
check $D/stage304/quick/measures.json f6a3ac45b780
check $D/stage305/score305.py 2eef42049537
check $D/stage317/plain317.py 86b931499eba
check $D/stage318/bias318.py eb2d752aa960
check $D/stage318/check318.py a7fa03d81427
check $D/stage318/why318.py 35f93aa4ae4f
check $D/stage323/codes323.py 50e7d3a457ff
check $D/stage323/ways323.py ea50b8780fe6
check $D/stage328/codes328.json 1707afa15d5f
check $D/stage328/pairs328.py 386e21a22dca
check $D/stage328/sets328.json f2f050b216f6
check $D/stage331/check331.py f563e5b7d1c2
check $D/stage331/graph331.py 7626005d9ff5
check $D/stage331/pc331.py 4fc3b20ba72f
check $D/stage339/one339.py 4eee152d8eee
check $D/stage350/net350.py b5cd8bb519e8
check $D/stage350/one350.py 22b5ce9ccefc
check $D/stage350/rules350.md c9d37cedde10
check $D/stage350/score350.py 1eb3d5c2db32
check $D/stage90/chart_check.py 978d7496f9c3
check $D/stage90/panel_check.py 92e7c6423f08
check $D/stage90/pool_check.py 2f8b736fe7ea
check $D/warm.py 69506dc92387
check eval/causal/latent_causal_discovery.py f32003e50618
check eval/causal/run_causal_recovery.py 5bfb00983f16
check eval/causal/tabular_discovery.py 0b0a034587e9
check eval/causal/tabular_scm.py 47f552f1880c
echo "$(date '+%F %T') stage 350 scoring ($1) on $(hostname); rules sha256 $(sha256sum "$H/rules350.md" | cut -c1-64)"
mkdir -p "$O/logs" "$O/parts"
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1
threads() { export OMP_NUM_THREADS=$1 OPENBLAS_NUM_THREADS=$1 MKL_NUM_THREADS=$1 THREADS=$1; }
SHIM=out/regional_pilot_20261028/shim:.

# 1. reading: stage 317's modules
READ=$H:$D/stage317:$D/stage305:$D/stage281:$D/stage260:$D/stage222:$D/stage251:$D/stage187:$D/stage288:$D/stage90:$D:$SHIM
tables=(--anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" --manifest "$A/bank_n4_64/manifest.csv")
threads 4
PYTHONPATH=$READ python -c "import core281, score260, score288, score305, plain317, own_parts, shared_measures, adni_anchors, width
for m, s in ((core281, 281), (score260, 260), (score288, 288), (score305, 305), (plain317, 317), (own_parts, 187), (shared_measures, 187), (adni_anchors, 187), (width, 187)):
    assert f'/stage{s}/' in m.__file__, m.__file__" || stop "a module comes from another stage"
PYTHONPATH=$READ python "$H/score350.py" join "$A" $mock > "$O/logs/join16.log" 2>&1 || stop "join: $(tail -n 1 "$O/logs/join16.log" | cut -c1-200)"
cat "$O/logs/join16.log"
for i in 0 1 2 3; do PYTHONPATH=$READ python "$H/score350.py" read "$A" $mock --part "$i/4" "${tables[@]}" > "$O/logs/read$i.log" 2>&1 & done
wait
for i in 0 1 2 3; do grep -q '^READ' "$O/logs/read$i.log" || echo "part $i did not finish: $(tail -n 1 "$O/logs/read$i.log" | cut -c1-160)"; done
threads 16
PYTHONPATH=$READ python "$H/score350.py" score "$O/score.json" "$A" $mock "${tables[@]}" > "$O/logs/score.log" 2>&1 || stop "score: $(tail -n 1 "$O/logs/score.log" | cut -c1-200)"
echo "$(date '+%F %T') reading done"

# 2. bias and graph: stage 339's modules
export PYTHONPATH=$H:$D/stage339:$D/stage328:$D/stage331:$D/stage323:$D/stage318:$D/stage305:$D/stage304/quick:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D:$SHIM:$A/stage115/vendor
threads 2
python - <<'END' || stop "a module comes from another place"
import importlib

for m, d in {"one339": "stage339", "pairs328": "stage328", "graph331": "stage331", "pc331": "stage331", "codes323": "stage323", "ways323": "stage323", "check318": "stage318", "bias304": "quick", "both304": "quick",
             "core281": "stage281", "score305": "stage305"}.items():
    f = importlib.import_module(m).__file__
    assert f.split("/")[-2] == d, (m, f)
END
one() { # TEST CODE HOW CHUNK: written whole or not at all; kept if it is there
    f=$1_$2_$3_${4/\//of}
    [ -s "$O/parts/$f.npz" ] && return 0
    python "$H/one350.py" "$1" "$T/$f.npz" --kind "$2" --how "$3" --chunk "$4" --w16 "$O/joined/W16_s0.npz" \
        --measures "$D/stage304/quick/measures.json" --adni "$A" --bank2 "$A/bank_n4_96" --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
        --manifest "$A/bank_n4_64/manifest.csv" --demographics "$A/stage112b/demographics.csv" --apoe "$A/stage112b/apoe.csv" --plasma "$A/stage115/upenn_plasma.csv" \
        --mmse "$A/stage115/mmse.csv" --tables146 "$A/stage146/tables" --tables173 "$A/stage173/tables" --ashs "$A/stage208/tables/ADNI_PICSLASHS_14Dec2026.csv" \
        > "$O/logs/$f.log" 2>&1 && cp "$T/$f.npz" "$O/parts/.$f.$(hostname)" && mv "$O/parts/.$f.$(hostname)" "$O/parts/$f.npz"
}
export -f one
parts() { python "$H/one350.py" list; } # TEST CODE HOW CHUNK
[ "$(parts | wc -l)" = 77 ] || stop "the list of parts"
parts | xargs -P 14 -L 1 bash -c 'one "$@"' _ || stop "a part failed: $(tail -q -n 1 "$O"/logs/bias_*.log "$O"/logs/graph_*.log | grep -v '^PART' | head -n 2 | cut -c1-160 | tr '\n' ' ')"
python "$H/one350.py" join "$O/result.json" $mock --parts "$O/parts" --measures "$D/stage304/quick/measures.json" --adni "$A" > "$O/logs/join.log" 2>&1 || stop "join: $(tail -n 1 "$O/logs/join.log" | cut -c1-200)"
n=$(cat "$O/score.json" "$O/result.json" "$O"/logs/*.log | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true)
[ "$n" = 0 ] || stop "the outputs hold a subject ID ($n lines)"

# 3. the rules
PYTHONPATH=$READ python "$H/score350.py" rules "$O/score.json" --summary "$O/rules_reading.txt" || stop "a gate of the reading fails"
python "$H/one350.py" rule "$O/result.json" --out "$O/rules_bias_graph.txt" || stop "a gate of the bias or graph test fails"
echo "$(date '+%F %T') SCORING DONE ($1)"

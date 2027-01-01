#!/bin/bash
# Stage 366 (rules: causal/stage366/NOTES.md): one CPU job, nothing trained; written by make_job.py. Stage 350's bias test on region codes and whole-brain codes side by side.
# Writes adni/stage366/: group results only; it refuses to finish if an output holds a subject ID. Always exits 0, because a non-zero exit makes Run:ai start the pod again;
# the last line says how it ended. A pod that is started again keeps the parts that are done.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
export D=out/burden_feasibility_20261102
export A=$D/adni H=$D/stage366
export O=$A/stage366
stop() { echo "$(date '+%F %T') SCORING FAILED: $*"; exit 0; }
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
check $D/stage304/quick/bias304.py cc98d4b877ca
check $D/stage304/quick/both304.py 584935bd9093
check $D/stage304/quick/measures.json f6a3ac45b780
check $D/stage305/score305.py 2eef42049537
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
check $D/stage350/one350.py 22b5ce9ccefc
check $D/stage90/chart_check.py 978d7496f9c3
check $D/stage90/panel_check.py 92e7c6423f08
check $D/stage90/pool_check.py 2f8b736fe7ea
check $D/warm.py 69506dc92387
check $A/stage350/parts/bias_E_FLAIR_0of6.npz 60cbfa934160
check $A/stage350/parts/bias_E_FLAIR_1of6.npz c285a61e1776
check $A/stage350/parts/bias_E_FLAIR_2of6.npz e1f291b86653
check $A/stage350/parts/bias_E_FLAIR_3of6.npz 3627bc9e2016
check $A/stage350/parts/bias_E_FLAIR_4of6.npz 88dae291f391
check $A/stage350/parts/bias_E_FLAIR_5of6.npz 9221a28326d6
check $A/stage350/parts/bias_E_side_0of6.npz 9ab9e1de4b61
check $A/stage350/parts/bias_E_side_1of6.npz 187ed54f3657
check $A/stage350/parts/bias_E_side_2of6.npz 7ee5a3308ccf
check $A/stage350/parts/bias_E_side_3of6.npz 4928d79d75c4
check $A/stage350/parts/bias_E_side_4of6.npz a93b52c7d5bb
check $A/stage350/parts/bias_E_side_5of6.npz eae85d86510f
check $A/stage350/parts/bias_E_T1_0of6.npz c045fc9bdeda
check $A/stage350/parts/bias_E_T1_1of6.npz 8622406b3caf
check $A/stage350/parts/bias_E_T1_2of6.npz a73082b0006d
check $A/stage350/parts/bias_E_T1_3of6.npz 2de2e48bc3b7
check $A/stage350/parts/bias_E_T1_4of6.npz 3fcfcb37e6c9
check $A/stage350/parts/bias_E_T1_5of6.npz 64c25995f5e3
check $A/stage350/parts/bias_R_FLAIR_0of6.npz 6db18b2d6620
check $A/stage350/parts/bias_R_FLAIR_1of6.npz f8a5d74ede57
check $A/stage350/parts/bias_R_FLAIR_2of6.npz a7e04ff23447
check $A/stage350/parts/bias_R_FLAIR_3of6.npz d84466bb7ec3
check $A/stage350/parts/bias_R_FLAIR_4of6.npz 1a73a35ea3c8
check $A/stage350/parts/bias_R_FLAIR_5of6.npz a90f4a6a4e1b
check $A/stage350/parts/bias_R_side_0of6.npz 167fb13aed9d
check $A/stage350/parts/bias_R_side_1of6.npz 9f4a03cd378e
check $A/stage350/parts/bias_R_side_2of6.npz 2a9b10b74dc6
check $A/stage350/parts/bias_R_side_3of6.npz 84db6dd9f2e0
check $A/stage350/parts/bias_R_side_4of6.npz e5bb1940d2b0
check $A/stage350/parts/bias_R_side_5of6.npz fae01310cbe6
check $A/stage350/parts/bias_R_T1_0of6.npz ad87a798b443
check $A/stage350/parts/bias_R_T1_1of6.npz 65ab4af9ee07
check $A/stage350/parts/bias_R_T1_2of6.npz a933d0049d12
check $A/stage350/parts/bias_R_T1_3of6.npz 205329f86a18
check $A/stage350/parts/bias_R_T1_4of6.npz 3c025efa35d1
check $A/stage350/parts/bias_R_T1_5of6.npz d9be507daab6
check $A/stage350/parts/bias_W16_FLAIR_0of6.npz bb2521f4340b
check $A/stage350/parts/bias_W16_FLAIR_1of6.npz 40346004550c
check $A/stage350/parts/bias_W16_FLAIR_2of6.npz b2f3f5de2586
check $A/stage350/parts/bias_W16_FLAIR_3of6.npz 9bf1319bca79
check $A/stage350/parts/bias_W16_FLAIR_4of6.npz 0f231c7fe9da
check $A/stage350/parts/bias_W16_FLAIR_5of6.npz c74f1839fb13
check $A/stage350/parts/bias_W16_side_0of6.npz 0396866b55e0
check $A/stage350/parts/bias_W16_side_1of6.npz 8c09860f0d3a
check $A/stage350/parts/bias_W16_side_2of6.npz 9f1d41ec616e
check $A/stage350/parts/bias_W16_side_3of6.npz b905d0e17120
check $A/stage350/parts/bias_W16_side_4of6.npz 2e5cecbcbf65
check $A/stage350/parts/bias_W16_side_5of6.npz 9e90075e88fa
check $A/stage350/parts/bias_W16_T1_0of6.npz 0f29c0fd572c
check $A/stage350/parts/bias_W16_T1_1of6.npz 0e9f2e9a097b
check $A/stage350/parts/bias_W16_T1_2of6.npz dd3a9a6bef0b
check $A/stage350/parts/bias_W16_T1_3of6.npz e7b71d4fb780
check $A/stage350/parts/bias_W16_T1_4of6.npz 89f6c8cb4a35
check $A/stage350/parts/bias_W16_T1_5of6.npz 5459b4d50edc
check $A/stage350/joined/W16_s0.npz a29946f53382
check $D/stage366/one366.py 180c8e6267b8
check $D/stage366/rules366.md 5f67cc42a119
echo "$(date '+%F %T') stage 366 scoring on $(hostname); rules sha256 $(sha256sum "$H/rules366.md" | cut -c1-64)"
mkdir -p "$O/logs" "$O/parts"
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 THREADS=2
SHIM=out/regional_pilot_20261028/shim:.
export PYTHONPATH=$H:$D/stage350:$D/stage339:$D/stage328:$D/stage331:$D/stage323:$D/stage318:$D/stage305:$D/stage304/quick:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D:$SHIM:$A/stage115/vendor
python - <<'END' || stop "a module comes from another place"
import importlib

for m, d in {"one350": "stage350", "one339": "stage339", "pairs328": "stage328", "graph331": "stage331", "pc331": "stage331", "codes323": "stage323", "ways323": "stage323", "check318": "stage318", "bias304": "quick", "both304": "quick",
             "core281": "stage281", "score305": "stage305"}.items():
    f = importlib.import_module(m).__file__
    assert f.split("/")[-2] == d, (m, f)
END
one() { # CODE HOW CHUNK: written whole or not at all; kept if it is there
    f=bias_$1_$2_${3/\//of}
    [ -s "$O/parts/$f.npz" ] && return 0
    python "$H/one366.py" bias "$T/$f.npz" --kind "$1" --how "$2" --chunk "$3" --w16 "$A/stage350/joined/W16_s0.npz" \
        --measures "$D/stage304/quick/measures.json" --adni "$A" --bank2 "$A/bank_n4_96" --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
        --manifest "$A/bank_n4_64/manifest.csv" --demographics "$A/stage112b/demographics.csv" --apoe "$A/stage112b/apoe.csv" --plasma "$A/stage115/upenn_plasma.csv" \
        --mmse "$A/stage115/mmse.csv" --tables146 "$A/stage146/tables" --tables173 "$A/stage173/tables" --ashs "$A/stage208/tables/ADNI_PICSLASHS_14Dec2026.csv" \
        > "$O/logs/$f.log" 2>&1 && cp "$T/$f.npz" "$O/parts/.$f.$(hostname)" && mv "$O/parts/.$f.$(hostname)" "$O/parts/$f.npz"
}
export -f one

parts() { python "$H/one366.py" list; } # CODE HOW CHUNK
[ "$(parts | wc -l)" = 126 ] || stop "the list of parts"
parts | xargs -P 14 -L 1 bash -c 'one "$@"' _ || stop "a part failed: $(tail -q -n 1 "$O"/logs/bias_*.log | grep -v '^PART' | head -n 2 | cut -c1-160 | tr '\n' ' ')"
echo "$(date '+%F %T') parts done"
python "$H/one366.py" join "$O/result.json" --parts "$O/parts" --measures "$D/stage304/quick/measures.json" --adni "$A" > "$O/logs/join.log" 2>&1 || stop "join: $(tail -n 1 "$O/logs/join.log" | cut -c1-200)"
n=$(cat "$O/result.json" "$O"/logs/*.log | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true)
[ "$n" = 0 ] || stop "the outputs hold a subject ID ($n lines)"
python "$H/one366.py" rule "$O/result.json" --out "$O/rules.txt" || stop "the gate fails"
echo "$(date '+%F %T') SCORING DONE"

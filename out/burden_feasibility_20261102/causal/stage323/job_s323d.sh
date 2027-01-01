#!/bin/bash
# Stage 323, part 4: every code in three other kinds of study (rules: causal/stage323/NOTES.md, "Part 4"). One CPU job, nothing trained.
# Writes adni/stage323d/: group results only; it refuses to finish if an output holds a subject
# ID. Always exits 0, because a non-zero exit makes Run:ai start the pod again; the last line says how it ended. A pod that is started again
# keeps the parts that are done.
#   bash out/burden_feasibility_20261102/stage323/job_s323d.sh
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
export D=out/burden_feasibility_20261102
export A=$D/adni O=$D/adni/stage323d
export T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
stop() { echo "$(date '+%F %T') OTHER-STUDIES TEST FAILED: $*"; exit 0; }
check() { # FILE SHA
    [ "$(sha256sum "$1" 2> /dev/null | cut -c1-12)" = "$2" ] || stop "$1 is not the checked $2"
}
check $D/stage323/studies323.py d786ae0f8fb0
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
# the codes: the two contrastive ones, the autoencoder, and stage 317's plain components
check $A/stage305/joined/R512_s42.npz f029bdc77ad7
check $A/stage305/joined/R512_s1.npz 09cadd78472d
check $A/stage305/joined/R512_s2.npz 07a93aa4d33b
check $A/stage272/exports_ckpt/adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_s42_step8k.npz 29212ee9aaf6
check $A/stage272/exports_ckpt/adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_s1_step16k.npz 0dd3c0132ad9
check $A/stage272/exports_ckpt/adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_s2_step8k.npz 2de3e93819fb
check $A/stage175/ae96_u512_s42/trained.npz 544636a3c0c4
check $A/stage175/ae96_u512_s1/trained.npz e212156cb35d
check $A/stage175/ae96_u512_s2/trained.npz fb9305529f80
check $A/stage317/codes/W512_s0.npz d9505d826a28
check $A/stage317/codes/P32_s0.npz 598e9bc3ba63
# what parts 1 and 2 saved
check $A/stage323/parts/best_both_R_0_0of6.npz 5b280765abff
check $A/stage323/parts/best_both_R_0_1of6.npz 2169112807db
check $A/stage323/parts/best_both_R_0_2of6.npz 6ce6306f7a72
check $A/stage323/parts/best_both_R_0_3of6.npz b9ebb7cf03ec
check $A/stage323/parts/best_both_R_0_4of6.npz 72ee20b8ffb4
check $A/stage323/parts/best_both_R_0_5of6.npz 085325e6962f
check $A/stage323/parts/two_FLAIR_R_0_0of1.npz aabdc8c6fce1
check $A/stage323/parts/two_T1_R_0_0of1.npz a9620e425f62
check $A/stage323/parts/best_both_E_0_0of6.npz 81d8db701d48
check $A/stage323/parts/best_both_E_0_1of6.npz 5defdb3f5067
check $A/stage323/parts/best_both_E_0_2of6.npz 8e43144a4dd9
check $A/stage323/parts/best_both_E_0_3of6.npz 73a53c0f8716
check $A/stage323/parts/best_both_E_0_4of6.npz b0b8e733206b
check $A/stage323/parts/best_both_E_0_5of6.npz 36d3fdf54ca1
check $A/stage323/parts/two_FLAIR_E_0_0of1.npz def04fd10e15
check $A/stage323/parts/two_T1_E_0_0of1.npz 36806fd86fbc
check $A/stage323b/parts/best_both_A_0of6.npz 19a04b6be8b0
check $A/stage323b/parts/best_both_A_1of6.npz 899bff4b9884
check $A/stage323b/parts/best_both_A_2of6.npz 50665f2c7967
check $A/stage323b/parts/best_both_A_3of6.npz 82ef9b45faed
check $A/stage323b/parts/best_both_A_4of6.npz 604a93e4cdf7
check $A/stage323b/parts/best_both_A_5of6.npz 7a67951274cc
check $A/stage323b/parts/two_T1_A_0of1.npz dce2e1851cf4
check $A/stage323b/parts/two_FLAIR_A_0of1.npz fbad4365b4cf
check $A/stage323b/parts/best_both_W_0of6.npz 5ee7bbb899db
check $A/stage323b/parts/best_both_W_1of6.npz 15dccb54186c
check $A/stage323b/parts/best_both_W_2of6.npz dae7ab25ec66
check $A/stage323b/parts/best_both_W_3of6.npz 3304b8dd74f2
check $A/stage323b/parts/best_both_W_4of6.npz 2a8dc0a3d083
check $A/stage323b/parts/best_both_W_5of6.npz 62b369537674
check $A/stage323b/parts/two_T1_W_0of1.npz 52362f93275f
check $A/stage323b/parts/two_FLAIR_W_0of1.npz 7fb055785711
check $A/stage323b/parts/best_both_Wraw_0of6.npz 30e609bd558e
check $A/stage323b/parts/best_both_Wraw_1of6.npz 04f5d1032abf
check $A/stage323b/parts/best_both_Wraw_2of6.npz 6b8453d117bb
check $A/stage323b/parts/best_both_Wraw_3of6.npz 0a04b5d0782d
check $A/stage323b/parts/best_both_Wraw_4of6.npz a546317222d4
check $A/stage323b/parts/best_both_Wraw_5of6.npz 06db27ec975c
check $A/stage323b/parts/two_T1_Wraw_0of1.npz cb93c4d705f5
check $A/stage323b/parts/two_FLAIR_Wraw_0of1.npz 948f6021425d
check $A/stage323b/parts/best_both_P_0of6.npz 9d5a82065fd5
check $A/stage323b/parts/best_both_P_1of6.npz 79545737aac1
check $A/stage323b/parts/best_both_P_2of6.npz c73902bc33a5
check $A/stage323b/parts/best_both_P_3of6.npz ee76c73dfd8f
check $A/stage323b/parts/best_both_P_4of6.npz 7f87ffc1f927
check $A/stage323b/parts/best_both_P_5of6.npz 1540767b94c8
check $A/stage323b/parts/two_T1_P_0of1.npz 82b56bbb0577
check $A/stage323b/parts/two_FLAIR_P_0of1.npz 65800ce242cf
check $A/stage323b/parts/best_both_Praw_0of6.npz 73a87af3e57b
check $A/stage323b/parts/best_both_Praw_1of6.npz fd20532ef066
check $A/stage323b/parts/best_both_Praw_2of6.npz dc7d111bd54b
check $A/stage323b/parts/best_both_Praw_3of6.npz b0995ff1360b
check $A/stage323b/parts/best_both_Praw_4of6.npz 69e92ac4dd95
check $A/stage323b/parts/best_both_Praw_5of6.npz e5f4aac0ea64
check $A/stage323b/parts/two_T1_Praw_0of1.npz 6a28754c76c6
check $A/stage323b/parts/two_FLAIR_Praw_0of1.npz fc77cf051b33
check $A/stage323c/parts/best_FLAIR_A_0of6.npz cef0e783916f
check $A/stage323c/parts/best_FLAIR_A_1of6.npz 8de4c074f66e
check $A/stage323c/parts/best_FLAIR_A_2of6.npz 2c34ef2ff74c
check $A/stage323c/parts/best_FLAIR_A_3of6.npz 7113394df72f
check $A/stage323c/parts/best_FLAIR_A_4of6.npz c968d36b5cce
check $A/stage323c/parts/best_FLAIR_A_5of6.npz 22096a659af4
check $A/stage323c/parts/best_FLAIR_E_0_0of6.npz e76286086671
check $A/stage323c/parts/best_FLAIR_E_0_1of6.npz 9b4f8c48e7e2
check $A/stage323c/parts/best_FLAIR_E_0_2of6.npz b84bc6e4153f
check $A/stage323c/parts/best_FLAIR_E_0_3of6.npz 3f9ad830e628
check $A/stage323c/parts/best_FLAIR_E_0_4of6.npz c7bd67c2c51b
check $A/stage323c/parts/best_FLAIR_E_0_5of6.npz 67251b0ef0f2
check $A/stage323c/parts/best_FLAIR_P_0of6.npz 60c7c658bf43
check $A/stage323c/parts/best_FLAIR_P_1of6.npz 64e789fb80eb
check $A/stage323c/parts/best_FLAIR_P_2of6.npz d9dc1a076acd
check $A/stage323c/parts/best_FLAIR_P_3of6.npz ee9a750853db
check $A/stage323c/parts/best_FLAIR_P_4of6.npz edff6a5fd721
check $A/stage323c/parts/best_FLAIR_P_5of6.npz a68b29c54605
check $A/stage323c/parts/best_FLAIR_Praw_0of6.npz 8ee89e0f0f7b
check $A/stage323c/parts/best_FLAIR_Praw_1of6.npz c220703bd91c
check $A/stage323c/parts/best_FLAIR_Praw_2of6.npz e70c732f30a8
check $A/stage323c/parts/best_FLAIR_Praw_3of6.npz e0a1b4df3e24
check $A/stage323c/parts/best_FLAIR_Praw_4of6.npz 470a7e2cb22f
check $A/stage323c/parts/best_FLAIR_Praw_5of6.npz 3ccd4d6ac170
check $A/stage323c/parts/best_FLAIR_R_0_0of6.npz 463862533095
check $A/stage323c/parts/best_FLAIR_R_0_1of6.npz 6c522cc9988e
check $A/stage323c/parts/best_FLAIR_R_0_2of6.npz 53d57b27a6d2
check $A/stage323c/parts/best_FLAIR_R_0_3of6.npz 94be922f8c36
check $A/stage323c/parts/best_FLAIR_R_0_4of6.npz 3eaa62b9cd6e
check $A/stage323c/parts/best_FLAIR_R_0_5of6.npz 31c53670bbc4
check $A/stage323c/parts/best_FLAIR_W_0of6.npz a64a2af96af1
check $A/stage323c/parts/best_FLAIR_W_1of6.npz 08b42d2b9c0c
check $A/stage323c/parts/best_FLAIR_W_2of6.npz 83f018dcd195
check $A/stage323c/parts/best_FLAIR_W_3of6.npz ca2db9283e19
check $A/stage323c/parts/best_FLAIR_W_4of6.npz 69da1c9a5f43
check $A/stage323c/parts/best_FLAIR_W_5of6.npz aec29e9f263a
check $A/stage323c/parts/best_FLAIR_Wraw_0of6.npz be812dacc41b
check $A/stage323c/parts/best_FLAIR_Wraw_1of6.npz 9cb977c0b5dc
check $A/stage323c/parts/best_FLAIR_Wraw_2of6.npz 415139f8a94c
check $A/stage323c/parts/best_FLAIR_Wraw_3of6.npz a0501c5aaf76
check $A/stage323c/parts/best_FLAIR_Wraw_4of6.npz e0f4627bf376
check $A/stage323c/parts/best_FLAIR_Wraw_5of6.npz 26d3417c5953
check $A/stage323c/parts/best_T1_A_0of6.npz bf2ce338ba69
check $A/stage323c/parts/best_T1_A_1of6.npz cd0cb203a6dd
check $A/stage323c/parts/best_T1_A_2of6.npz e965ca0113d4
check $A/stage323c/parts/best_T1_A_3of6.npz 2ce44cb2be87
check $A/stage323c/parts/best_T1_A_4of6.npz 2300630dee51
check $A/stage323c/parts/best_T1_A_5of6.npz c044aea79938
check $A/stage323c/parts/best_T1_E_0_0of6.npz 08ecc16cc9e3
check $A/stage323c/parts/best_T1_E_0_1of6.npz bae8bc5e168b
check $A/stage323c/parts/best_T1_E_0_2of6.npz ec43bec7806a
check $A/stage323c/parts/best_T1_E_0_3of6.npz e841ad98f7fb
check $A/stage323c/parts/best_T1_E_0_4of6.npz dfd75f881542
check $A/stage323c/parts/best_T1_E_0_5of6.npz 84687274ed97
check $A/stage323c/parts/best_T1_P_0of6.npz dbf0bb4bb081
check $A/stage323c/parts/best_T1_P_1of6.npz 97adbf733557
check $A/stage323c/parts/best_T1_P_2of6.npz 0c5e679e3fd3
check $A/stage323c/parts/best_T1_P_3of6.npz 70268075b9fa
check $A/stage323c/parts/best_T1_P_4of6.npz e548ca54c698
check $A/stage323c/parts/best_T1_P_5of6.npz 8ea9c107c4d9
check $A/stage323c/parts/best_T1_Praw_0of6.npz 2040fd75f3ca
check $A/stage323c/parts/best_T1_Praw_1of6.npz 0aa013cfaf0c
check $A/stage323c/parts/best_T1_Praw_2of6.npz b1886b4476e9
check $A/stage323c/parts/best_T1_Praw_3of6.npz 08428ebdb8c8
check $A/stage323c/parts/best_T1_Praw_4of6.npz d99ade85375e
check $A/stage323c/parts/best_T1_Praw_5of6.npz 02371321e905
check $A/stage323c/parts/best_T1_R_0_0of6.npz af0fd5384769
check $A/stage323c/parts/best_T1_R_0_1of6.npz 86747b9b2c57
check $A/stage323c/parts/best_T1_R_0_2of6.npz 003c5f382179
check $A/stage323c/parts/best_T1_R_0_3of6.npz 8eac12369cae
check $A/stage323c/parts/best_T1_R_0_4of6.npz 318ed8b88aec
check $A/stage323c/parts/best_T1_R_0_5of6.npz 2cb6fcbf74bb
check $A/stage323c/parts/best_T1_W_0of6.npz 96ea1279b408
check $A/stage323c/parts/best_T1_W_1of6.npz 8060ede9aca1
check $A/stage323c/parts/best_T1_W_2of6.npz 91635c87dfc5
check $A/stage323c/parts/best_T1_W_3of6.npz 29f7f3170917
check $A/stage323c/parts/best_T1_W_4of6.npz 491cbbfb3d64
check $A/stage323c/parts/best_T1_W_5of6.npz 6b30a1b18e34
check $A/stage323c/parts/best_T1_Wraw_0of6.npz f362e5992739
check $A/stage323c/parts/best_T1_Wraw_1of6.npz 4800e1e394a1
check $A/stage323c/parts/best_T1_Wraw_2of6.npz ebcc9d23f28d
check $A/stage323c/parts/best_T1_Wraw_3of6.npz 7eebdb979a32
check $A/stage323c/parts/best_T1_Wraw_4of6.npz d0cbbf67c45b
check $A/stage323c/parts/best_T1_Wraw_5of6.npz ff68a7d53d5a
export PYTHONPATH=$D/stage323:$D/stage318:$D/stage305:$D/stage304/quick:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 THREADS=4 PYTHONWARNINGS=ignore
mkdir -p "$O/logs" "$O/parts"
echo "$(date '+%F %T') stage 323 other-studies test on $(hostname)"
python - <<'PY' || stop "a module comes from another place"
import importlib

want = {"studies323": "stage323", "codes323": "stage323", "ways323": "stage323", "why318": "stage318", "check318": "stage318", "bias318": "stage318", "score305": "stage305", "both304": "quick", "bias304": "quick", "score281": "stage281", "core281": "stage281", "score260": "stage260",
        "score251": "stage251", "subfields208": "stage208", "panel_check": "stage90", "pool_check": "stage90", "residual": "burden_feasibility_20261102"}
want.update({m: "stage187" for m in ("adni_anchors", "added_value", "code_to_code", "biomarker_graph", "more_labels", "adni_confounding", "own_parts", "shared_measures",
                                     "adni_audit", "new_labels", "swap_tests", "width", "recross", "leftover_tests", "name_content", "both_views", "verify")})
for m, d in want.items():
    f = importlib.import_module(m).__file__
    assert f.split("/")[-2] == d, (m, f)
print("modules from", sorted(set(want.values())))
PY
one() { # HOW CODE CHUNK: written whole or not at all; kept if it is there
    f=$1_$2_${3/\//of}
    [ -s "$O/parts/$f.npz" ] && return 0
    python "$D/stage323/studies323.py" part "$T/$f.npz" --how "$1" --code "$2" --chunk "$3" \
        --measures "$D/stage304/quick/measures.json" --adni "$A" --bank2 "$A/bank_n4_96" \
        --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" --manifest "$A/bank_n4_64/manifest.csv" \
        --demographics "$A/stage112b/demographics.csv" --apoe "$A/stage112b/apoe.csv" \
        --plasma "$A/stage115/upenn_plasma.csv" --mmse "$A/stage115/mmse.csv" --tables146 "$A/stage146/tables" \
        --tables173 "$A/stage173/tables" --ashs "$A/stage208/tables/ADNI_PICSLASHS_14Dec2026.csv" \
        > "$O/logs/$f.log" 2>&1 && cp "$T/$f.npz" "$O/parts/.$f.$(hostname)" && mv "$O/parts/.$f.$(hostname)" "$O/parts/$f.npz"
}
export -f one
# the parts: HOW CODE CHUNK
parts() { python "$D/stage323/studies323.py" list; }
[ "$(parts | wc -l)" = 150 ] || stop "the list of parts"
parts | xargs -P 8 -L 1 bash -c 'one "$@"' _ || stop "a part failed: $(tail -q -n 1 "$O"/logs/*.log | grep -v '^PART' | head -n 2 | cut -c1-160 | tr '\n' ' ')"
echo "$(date '+%F %T') every part is done"
python "$D/stage323/studies323.py" join "$O/result.json" --parts "$O/parts" --parts1 "$A/stage323/parts" --parts2 "$A/stage323b/parts" --parts3 "$A/stage323c/parts" \
    > "$O/logs/join.log" 2>&1 || stop "join: $(tail -n 1 "$O/logs/join.log" | cut -c1-200)"
n=$(cat "$O/result.json" "$O"/logs/*.log | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true)
[ "$n" = 0 ] || stop "the outputs hold a subject ID ($n lines)"
python "$D/stage323/studies323.py" rule "$O/result.json" --out "$O/rule.txt" || stop "rule"
echo "$(date '+%F %T') OTHER-STUDIES TEST DONE"

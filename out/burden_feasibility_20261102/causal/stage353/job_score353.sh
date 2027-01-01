#!/bin/bash
# Stage 353 (rules: causal/stage353/NOTES.md): reading, bias and causal graphs of the tuned autoencoder against stage 344's contrastive model and autoencoder. One CPU job, nothing
# trained; written by make_score353.py from stage 344's job. Writes adni/stage353/: group results only; it refuses to finish if an output holds a subject ID. Always exits 0; the
# last line says how it ended. A pod that is started again keeps the parts that are done.   bash out/burden_feasibility_20261102/stage353/job_score353.sh
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
export D=out/burden_feasibility_20261102
export A=$D/adni O=$D/adni/stage353
export T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
stop() { echo "$(date '+%F %T') TUNED PAIR FAILED: $*"; exit 0; }
check() { # FILE SHA
    [ "$(sha256sum "$1" 2> /dev/null | cut -c1-12)" = "$2" ] || stop "$1 is not the checked $2"
}
check $A/bank_n4_64/manifest.csv 23f7a76184c5
check $A/stage105/anchors.csv 9b483b2b54c1
check $A/stage115/vendor/causallearn/search/ConstraintBased/PC.py c2f4736f4c2f
check $A/stage115/vendor/causallearn/utils/PCUtils/SkeletonDiscovery.py ef41baac36a2
check $A/stage115/vendor/causallearn/utils/cit.py 0d3db1108398
check $A/stage138/freesurfer.csv c121d1fd11f4
check $A/stage175/ae96_u512_s1/trained.npz e212156cb35d
check $A/stage175/ae96_u512_s2/trained.npz fb9305529f80
check $A/stage175/ae96_u512_s42/trained.npz 544636a3c0c4
check $A/stage272/exports_ckpt/adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_s1_step16k.npz 0dd3c0132ad9
check $A/stage272/exports_ckpt/adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_s2_step8k.npz 2de3e93819fb
check $A/stage272/exports_ckpt/adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_s42_step8k.npz 29212ee9aaf6
check $A/stage304/quick/result.json 5963abfdbfa4
check $A/stage305/joined/R512_s1.npz 09cadd78472d
check $A/stage305/joined/R512_s2.npz 07a93aa4d33b
check $A/stage305/joined/R512_s42.npz f029bdc77ad7
check $A/stage313/score/parts/read_P1_FLAIR.npz 05e5d12e043e
check $A/stage313/score/parts/read_P1_T1.npz c06e40918bdf
check $A/stage313/score/parts/read_P1_both.npz f5d4fdf32d73
check $A/stage313/score/parts/read_P1t_FLAIR.npz c97b9eb4026c
check $A/stage313/score/parts/read_P1t_T1.npz 40ad9541d778
check $A/stage313/score/parts/read_P1t_both.npz 6c36261c081a
check $A/stage313/score/parts/read_R128_FLAIR.npz ceb225889947
check $A/stage313/score/parts/read_R128_T1.npz 8bc55855a61e
check $A/stage313/score/parts/read_R128_average.npz 88ba8f7d6f4f
check $A/stage313/score/parts/read_R128_both.npz b1a0fe522561
check $A/stage313/score/parts/read_R1_FLAIR.npz 8196448dee86
check $A/stage313/score/parts/read_R1_T1.npz ff792992abee
check $A/stage313/score/parts/read_R1_average.npz cf39f1ad41b6
check $A/stage313/score/parts/read_R1_both.npz 90ff7b64fd89
check $A/stage313/score/parts/read_R256_FLAIR.npz 5cbafe8e4c0f
check $A/stage313/score/parts/read_R256_T1.npz ee39989c7275
check $A/stage313/score/parts/read_R256_average.npz 0ed06dee40f7
check $A/stage313/score/parts/read_R256_both.npz 35b619bc625b
check $A/stage313/score/parts/read_R64_FLAIR.npz 6735a0c323a4
check $A/stage313/score/parts/read_R64_T1.npz d01380b66a89
check $A/stage313/score/parts/read_R64_average.npz 301a11ebe48a
check $A/stage313/score/parts/read_R64_both.npz 78a6701aed64
check $A/stage315/score/parts/read_P128_FLAIR.npz 09fa9e4ad378
check $A/stage315/score/parts/read_P128_T1.npz b9aa9d59b913
check $A/stage315/score/parts/read_P128_both.npz d9314f96d265
check $A/stage315/score/parts/read_P128t_FLAIR.npz 8d1b24cda09f
check $A/stage315/score/parts/read_P128t_T1.npz a92e7afa3357
check $A/stage315/score/parts/read_P128t_both.npz e512b9adf167
check $A/stage315/score/parts/read_P256_FLAIR.npz 048fc417999d
check $A/stage315/score/parts/read_P256_T1.npz f7e2fa8edde0
check $A/stage315/score/parts/read_P256_both.npz d06d501079f5
check $A/stage315/score/parts/read_P256t_FLAIR.npz d479b312e160
check $A/stage315/score/parts/read_P256t_T1.npz 03bc8919be83
check $A/stage315/score/parts/read_P256t_both.npz 8179b685f684
check $A/stage315/score/parts/read_P64_FLAIR.npz e4b8491dbecf
check $A/stage315/score/parts/read_P64_T1.npz 53326b5580a4
check $A/stage315/score/parts/read_P64_both.npz 426972f50d33
check $A/stage315/score/parts/read_P64t_FLAIR.npz b8b5c83c5b79
check $A/stage315/score/parts/read_P64t_T1.npz 335aaa73ba77
check $A/stage315/score/parts/read_P64t_both.npz 9b0e59af4c52
check $A/stage317/codes/P32_s0.npz 598e9bc3ba63
check $A/stage317/codes/W512_s0.npz d9505d826a28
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
check $D/stage344/fair344.py 315943a53d50
check $D/stage344/recount344.py b9aac67e953a
check $D/stage353/fair353.py dc32735c9cf9
check $D/stage353/recount353.py 528b015a61d1
check $A/stage344/result.json f5c39b6f6dcd
check $D/stage90/chart_check.py 978d7496f9c3
check $D/stage90/panel_check.py 92e7c6423f08
check $D/stage90/pool_check.py 2f8b736fe7ea
check $D/warm.py 69506dc92387
check eval/causal/latent_causal_discovery.py f32003e50618
check eval/causal/run_causal_recovery.py 5bfb00983f16
check eval/causal/tabular_discovery.py 0b0a034587e9
check eval/causal/tabular_scm.py 47f552f1880c
saved=$(for k in Se Qe; do for h in T1 FLAIR side; do for i in 0 1 2 3 4 5; do echo "$A/stage344/parts/bias_${k}_${h}_${i}of6.npz"; done; done; for h in T1 FLAIR both; do echo "$A/stage344/parts/graph_${k}_${h}_0of1.npz"; done; done)
[ "$(cat $saved 2> /dev/null | sha256sum | cut -c1-12)" = "174e3e6547bd" ] || stop "stage 344's saved parts are not the checked ones"
export PYTHONPATH=$D/stage353:$D/stage344:$D/stage339:$D/stage328:$D/stage331:$D/stage323:$D/stage318:$D/stage305:$D/stage304/quick:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D:out/regional_pilot_20261028/shim:.:$A/stage115/vendor
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 THREADS=2 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1
echo "$(date '+%F %T') stage 353 tuned pair on $(hostname)"
python - <<'END' || stop "a module comes from another place"
import importlib

for m, d in {'fair353': 'stage353', 'recount344': 'stage344', 'fair344': 'stage344', 'one339': 'stage339', 'pairs328': 'stage328', 'graph331': 'stage331', 'pc331': 'stage331', 'codes323': 'stage323', 'ways323': 'stage323', 'check318': 'stage318', 'bias304': 'quick', 'both304': 'quick', 'core281': 'stage281'}.items():
    f = importlib.import_module(m).__file__
    assert f.split("/")[-2] == d, (m, f)
END
python "$D/stage353/fair353.py" files --adni "$A" || stop "a code file is not the named one"
mkdir -p "$O/logs" "$O/parts"
one() { # TEST CODE HOW CHUNK: written whole or not at all; kept if it is there
    f=$1_$2_$3_${4/\//of}
    [ -s "$O/parts/$f.npz" ] && return 0
    python "$D/stage353/fair353.py" "$1" "$T/$f.npz" --kind "$2" --how "$3" --chunk "$4" \
        --measures "$D/stage304/quick/measures.json" --adni "$A" --bank2 "$A/bank_n4_96" --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
        --manifest "$A/bank_n4_64/manifest.csv" --demographics "$A/stage112b/demographics.csv" --apoe "$A/stage112b/apoe.csv" --plasma "$A/stage115/upenn_plasma.csv" \
        --mmse "$A/stage115/mmse.csv" --tables146 "$A/stage146/tables" --tables173 "$A/stage173/tables" --ashs "$A/stage208/tables/ADNI_PICSLASHS_14Dec2026.csv" \
        > "$O/logs/$f.log" 2>&1 && cp "$T/$f.npz" "$O/parts/.$f.$(hostname)" && mv "$O/parts/.$f.$(hostname)" "$O/parts/$f.npz"
}
export -f one
parts() { python "$D/stage353/fair353.py" list; } # TEST CODE HOW CHUNK
[ "$(parts | wc -l)" = 74 ] || stop "the list of parts"
parts | xargs -P 14 -L 1 bash -c 'one "$@"' _ || stop "a part failed: $(tail -q -n 1 "$O"/logs/*.log | grep -v '^PART' | head -n 2 | cut -c1-160 | tr '\n' ' ')"
echo "$(date '+%F %T') every part is done"
python "$D/stage353/fair353.py" join "$O/result.json" --parts "$O/parts" --measures "$D/stage304/quick/measures.json" --adni "$A" \
    > "$O/logs/join.log" 2>&1 || stop "join: $(tail -n 1 "$O/logs/join.log" | cut -c1-200)"
n=$(cat "$O/result.json" "$O"/logs/*.log | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true)
[ "$n" = 0 ] || stop "the outputs hold a subject ID ($n lines)"
python "$D/stage353/fair353.py" rule "$O/result.json" --out "$O/rule.txt" || stop "rule"
python "$D/stage353/recount353.py" "$O/result.json" --rule "$O/rule.txt" --adni "$A" --parts "$O/parts" --gentle "a tenth" 2>&1 | tee "$O/logs/recount.log"
grep -q '^RECOUNT AGREES' "$O/logs/recount.log" || stop "the recount disagrees"
echo "$(date '+%F %T') TUNED PAIR DONE"

#!/bin/bash
# Stage 323: two ways to turn what the regional code holds into less bias (rules: causal/stage323/NOTES.md). One CPU job, nothing trained.
# Writes adni/stage323/: group results only; it refuses to finish if an output holds a subject ID. Always exits 0, because a non-zero exit
# makes Run:ai start the pod again; the last line says how it ended. A pod that is started again keeps the parts that are done.
#   bash out/burden_feasibility_20261102/stage323/job_s323.sh
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
export D=out/burden_feasibility_20261102
export A=$D/adni O=$D/adni/stage323
export T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
stop() { echo "$(date '+%F %T') WAYS TEST FAILED: $*"; exit 0; }
check() { # FILE SHA
    [ "$(sha256sum "$1" 2> /dev/null | cut -c1-12)" = "$2" ] || stop "$1 is not the checked $2"
}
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
# the codes: the regional one, and the whole-brain one's three files
check $A/stage305/joined/R512_s42.npz f029bdc77ad7
check $A/stage305/joined/R512_s1.npz 09cadd78472d
check $A/stage305/joined/R512_s2.npz 07a93aa4d33b
check $A/stage272/exports_ckpt/adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_s42_step8k.npz 29212ee9aaf6
check $A/stage272/exports_ckpt/adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_s1_step16k.npz 0dd3c0132ad9
check $A/stage272/exports_ckpt/adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_s2_step8k.npz 2de3e93819fb
# what the first part of this stage and stage 304 found with them
check $A/stage318/parts/best_both_E_0of6.npz 2e288937f3c8
check $A/stage318/parts/best_both_E_1of6.npz fd7b0a729003
check $A/stage318/parts/best_both_E_2of6.npz 5de2dde33b67
check $A/stage318/parts/best_both_E_3of6.npz 9dc83a9ea01c
check $A/stage318/parts/best_both_E_4of6.npz 9962c2865242
check $A/stage318/parts/best_both_E_5of6.npz fd5e894c9a6c
check $A/stage318/parts/two_T1_E_0of1.npz 15ab817098c9
check $A/stage318/parts/two_FLAIR_E_0of1.npz fc89f9bd153a
check $A/stage304/bias/parts/best_both_R_0of6.npz 8fed35218645
check $A/stage304/bias/parts/best_both_R_1of6.npz 05ba475efb49
check $A/stage304/bias/parts/best_both_R_2of6.npz 5de5f22c7b5f
check $A/stage304/bias/parts/best_both_R_3of6.npz 8b6140267e1c
check $A/stage304/bias/parts/best_both_R_4of6.npz 64af285c00c6
check $A/stage304/bias/parts/best_both_R_5of6.npz 467ef01a25bf
check $A/stage304/bias/parts/two_T1_R_0of1.npz 899e5bb071e9
check $A/stage304/bias/parts/two_FLAIR_R_0of1.npz d11bdd794a8b
export PYTHONPATH=$D/stage323:$D/stage318:$D/stage305:$D/stage304/quick:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 THREADS=4 PYTHONWARNINGS=ignore
mkdir -p "$O/logs" "$O/parts"
echo "$(date '+%F %T') stage 323 ways test on $(hostname)"
python - <<'PY' || stop "a module comes from another place"
import importlib

want = {"ways323": "stage323", "why318": "stage318", "check318": "stage318", "bias318": "stage318", "score305": "stage305", "both304": "quick", "bias304": "quick", "score281": "stage281", "core281": "stage281", "score260": "stage260",
        "score251": "stage251", "subfields208": "stage208", "panel_check": "stage90", "pool_check": "stage90", "residual": "burden_feasibility_20261102"}
want.update({m: "stage187" for m in ("adni_anchors", "added_value", "code_to_code", "biomarker_graph", "more_labels", "adni_confounding", "own_parts", "shared_measures",
                                     "adni_audit", "new_labels", "swap_tests", "width", "recross", "leftover_tests", "name_content", "both_views", "verify")})
for m, d in want.items():
    f = importlib.import_module(m).__file__
    assert f.split("/")[-2] == d, (m, f)
print("modules from", sorted(set(want.values())))
PY
one() { # SET HOW CODE NUMBERS CHUNK: written whole or not at all; kept if it is there
    f=$1_$2_$3_$4_${5/\//of}
    [ -s "$O/parts/$f.npz" ] && return 0
    python "$D/stage323/ways323.py" part "$T/$f.npz" --set "$1" --how "$2" --code "$3" --numbers "$4" --chunk "$5" \
        --measures "$D/stage304/quick/measures.json" --adni "$A" --bank2 "$A/bank_n4_96" \
        --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" --manifest "$A/bank_n4_64/manifest.csv" \
        --demographics "$A/stage112b/demographics.csv" --apoe "$A/stage112b/apoe.csv" \
        --plasma "$A/stage115/upenn_plasma.csv" --mmse "$A/stage115/mmse.csv" --tables146 "$A/stage146/tables" \
        --tables173 "$A/stage173/tables" --ashs "$A/stage208/tables/ADNI_PICSLASHS_14Dec2026.csv" \
        > "$O/logs/$f.log" 2>&1 && cp "$T/$f.npz" "$O/parts/.$f.$(hostname)" && mv "$O/parts/.$f.$(hostname)" "$O/parts/$f.npz"
}
export -f one
# the parts: SET HOW CODE NUMBERS CHUNK
parts() { python "$D/stage323/ways323.py" list; }
[ "$(parts | wc -l)" = 62 ] || stop "the list of parts"
parts | xargs -P 8 -L 1 bash -c 'one "$@"' _ || stop "a part failed: $(tail -q -n 1 "$O"/logs/*.log | grep -v '^PART' | head -n 2 | cut -c1-160 | tr '\n' ' ')"
echo "$(date '+%F %T') every part is done"
python "$D/stage323/ways323.py" join "$O/result.json" --parts "$O/parts" --parts318 "$A/stage318/parts" --parts304 "$A/stage304/bias/parts" \
    > "$O/logs/join.log" 2>&1 || stop "join: $(tail -n 1 "$O/logs/join.log" | cut -c1-200)"
n=$(cat "$O/result.json" "$O"/logs/*.log | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true)
[ "$n" = 0 ] || stop "the outputs hold a subject ID ($n lines)"
python "$D/stage323/ways323.py" rule "$O/result.json" --out "$O/rule.txt" || stop "rule"
echo "$(date '+%F %T') WAYS TEST DONE"

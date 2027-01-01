#!/bin/bash
# Stage 318, stage 304's lesion bias test with stage 305's regional code (rules: causal/stage318/NOTES.md): one CPU job, nothing trained.
# Writes adni/stage318/: group results only; it refuses to finish if an output holds a subject ID. Always exits 0, because a non-zero exit
# makes Run:ai start the pod again; the last line says how it ended. A pod that is started again keeps the parts that are done.
#   bash out/burden_feasibility_20261102/stage318/job_s318.sh
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
export D=out/burden_feasibility_20261102
export A=$D/adni O=$D/adni/stage318
export T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
stop() { echo "$(date '+%F %T') BIAS TEST FAILED: $*"; exit 0; }
check() { # FILE SHA
    [ "$(sha256sum "$1" 2> /dev/null | cut -c1-12)" = "$2" ] || stop "$1 is not the checked $2"
}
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
# the regional code and three R_stop seeds joined, as stage 305 wrote and read them; stage 304's and 305's results
check $A/stage305/joined/R512_s42.npz f029bdc77ad7
check $A/stage305/joined/R512_s1.npz 09cadd78472d
check $A/stage305/joined/R512_s2.npz 07a93aa4d33b
check $A/stage305/joined/C1536_s0.npz 39dcc17a6675
check $A/stage272/exports_ckpt/adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_s42_step8k.npz 29212ee9aaf6
check $A/stage304/bias/result.json 687876a8544f
check $A/stage305/score.json 58687bb3a7e7
export PYTHONPATH=$D/stage318:$D/stage305:$D/stage304/quick:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 THREADS=4 PYTHONWARNINGS=ignore
mkdir -p "$O/logs" "$O/parts"
echo "$(date '+%F %T') stage 318 bias test on $(hostname)"
python - <<'PY' || stop "a module comes from another place"
import importlib

want = {"bias318": "stage318", "score305": "stage305", "both304": "quick", "bias304": "quick", "score281": "stage281", "core281": "stage281", "score260": "stage260",
        "score251": "stage251", "subfields208": "stage208", "panel_check": "stage90", "pool_check": "stage90", "residual": "burden_feasibility_20261102"}
want.update({m: "stage187" for m in ("adni_anchors", "added_value", "code_to_code", "biomarker_graph", "more_labels", "adni_confounding", "own_parts", "shared_measures",
                                     "adni_audit", "new_labels", "swap_tests", "width", "recross", "leftover_tests", "name_content", "both_views", "verify")})
for m, d in want.items():
    f = importlib.import_module(m).__file__
    assert f.split("/")[-2] == d, (m, f)
print("modules from", sorted(set(want.values())))
PY
one() { # SET HOW CODE CHUNK OF: written whole or not at all; kept if it is there
    f=$1_$2_$3_$4of$5.npz
    [ -s "$O/parts/$f" ] && return 0
    python "$D/stage318/bias318.py" part "$T/$f" --set "$1" --how "$2" --code "$3" --chunk "$4/$5" \
        --measures "$D/stage304/quick/measures.json" --adni "$A" --bank2 "$A/bank_n4_96" \
        --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" --manifest "$A/bank_n4_64/manifest.csv" \
        --demographics "$A/stage112b/demographics.csv" --apoe "$A/stage112b/apoe.csv" \
        --plasma "$A/stage115/upenn_plasma.csv" --mmse "$A/stage115/mmse.csv" --tables146 "$A/stage146/tables" \
        --tables173 "$A/stage173/tables" --ashs "$A/stage208/tables/ADNI_PICSLASHS_14Dec2026.csv" \
        > "$O/logs/$1_$2_$3_$4.log" 2>&1 && cp "$T/$f" "$O/parts/.$f.$(hostname)" && mv "$O/parts/.$f.$(hostname)" "$O/parts/$f"
}
export -f one
# the parts: SET HOW CODE CHUNK OF
parts() {
    for h in both T1 FLAIR; do echo "two $h K 0 1"; done
    for i in 0 1 2 3 4 5; do echo "best both E $i 6"; done
    echo "ucd both E 0 1"
    for h in T1 FLAIR; do echo "two $h E 0 1"; done
    for h in both T1 FLAIR; do echo "two $h J 0 1"; done
}
# end of the parts
parts | xargs -P 8 -L 1 bash -c 'one "$@"' _ || stop "a part failed: $(tail -q -n 1 "$O"/logs/*.log | grep -v '^PART' | head -n 2 | cut -c1-160 | tr '\n' ' ')"
echo "$(date '+%F %T') every part is done"
python "$D/stage318/bias318.py" join "$O/result.json" --parts "$O/parts" --parts304 "$A/stage304/bias/parts" --measures "$D/stage304/quick/measures.json" \
    --ref304 "$A/stage304/bias/result.json" --ref305 "$A/stage305/score.json" > "$O/logs/join.log" 2>&1 || stop "join: $(tail -n 1 "$O/logs/join.log" | cut -c1-200)"
n=$(cat "$O/result.json" "$O"/logs/*.log | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true)
[ "$n" = 0 ] || stop "the outputs hold a subject ID ($n lines)"
python "$D/stage318/bias318.py" rule "$O/result.json" --out "$O/rule.txt" || stop "rule"
echo "$(date '+%F %T') BIAS TEST DONE"

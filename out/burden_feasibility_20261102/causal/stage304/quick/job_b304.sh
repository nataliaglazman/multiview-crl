#!/bin/bash
# Stage 304, the bias test (rules R1 to R3 in causal/stage304/NOTES.md, written before this code or any result): one CPU job, nothing
# trained. One real measure drives a simulated treatment and outcome; how much bias is left after adjusting for a code. Inside Run:ai:
#   bash out/burden_feasibility_20261102/stage304/quick/job_b304.sh
# Writes adni/stage304/bias/ (group results only); refuses if an output holds a subject ID. The image's components are per person: they
# stay in the pod's temporary folder and are deleted at the end. job_q304.sh, adapted.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
export D=out/burden_feasibility_20261102
export A=$D/adni
export O=$A/stage304/bias
export T=$(mktemp -d)
mkdir -p "$O/logs" "$O/parts"
trap 'c=$?; rm -rf "$T"; echo "$(date "+%F %T") $(hostname) exit $c" >> "$O/logs/exits.txt"' EXIT
check() { # FILE SHA
    [ "$(sha256sum "$1" | cut -c1-12)" = "$2" ] || { echo "REFUSED: $1 is not the checked $2"; exit 2; }
}
check $D/stage304/quick/both304.py 584935bd9093
check $D/stage304/quick/bias304.py cc98d4b877ca
check $D/stage304/quick/widths304.py 4fe2ed963579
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
# gate 1: the six code files, unchanged since before stage 281 read them (files of 10 and 19 December, its result of the 20th)
R=$A/stage272/exports_ckpt/adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly
check ${R}_s42_step8k.npz 29212ee9aaf6
check ${R}_s1_step16k.npz 0dd3c0132ad9
check ${R}_s2_step8k.npz 2de3e93819fb
check $A/stage175/ae96_u512_s42/trained.npz 544636a3c0c4
check $A/stage175/ae96_u512_s1/trained.npz e212156cb35d
check $A/stage175/ae96_u512_s2/trained.npz fb9305529f80
check $A/stage281/score.json 455101357211
check $A/stage304/quick/result.json 5963abfdbfa4
check $A/stage304/widths/result.json 935e2f29235d
export PYTHONPATH=$D/stage304/quick:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 THREADS=4 PYTHONWARNINGS=ignore
P=$D/stage304/quick/bias304.py
echo "$(date '+%F %T') bias test on $(hostname)"
python - <<'PY'
import importlib

want = {"both304": "quick", "bias304": "quick", "widths304": "quick", "score281": "stage281", "core281": "stage281", "score260": "stage260", "score251": "stage251",
        "subfields208": "stage208", "panel_check": "stage90", "pool_check": "stage90",
        "residual": "burden_feasibility_20261102"}
want.update({m: "stage187" for m in ("adni_anchors", "added_value", "code_to_code", "biomarker_graph", "more_labels",
                                     "adni_confounding", "own_parts", "shared_measures", "adni_audit", "new_labels",
                                     "swap_tests", "width", "recross", "leftover_tests", "name_content",
                                     "both_views", "verify")})
for m, d in want.items():
    f = importlib.import_module(m).__file__
    assert f.split("/")[-2] == d, (m, f)
print("modules from", sorted(set(want.values())))
PY
one() { # SET HOW CODE I N
    python "$D/stage304/quick/bias304.py" part "$O/parts/$1_$2_$3_$4of$5.npz" --set "$1" --how "$2" --code "$3" --chunk "$4/$5" \
        --measures "$D/stage304/quick/measures.json" --image "$T/image.npz" --adni "$A" --bank2 "$A/bank_n4_96" \
        --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" --manifest "$A/bank_n4_64/manifest.csv" \
        --demographics "$A/stage112b/demographics.csv" --apoe "$A/stage112b/apoe.csv" \
        --plasma "$A/stage115/upenn_plasma.csv" --mmse "$A/stage115/mmse.csv" --tables146 "$A/stage146/tables" \
        --tables173 "$A/stage173/tables" --ashs "$A/stage208/tables/ADNI_PICSLASHS_14Dec2026.csv" \
        > "$O/logs/$1_$2_$3_$4.log" 2>&1
}
export -f one
python "$D/stage304/quick/both304.py" image "$T/image.npz" --bank2 "$A/bank_n4_96" > "$O/logs/image.log" 2>&1
echo "$(date '+%F %T') the image's components are ready"
{
    for i in 0 1 2 3 4 5; do for c in R A; do echo "best both $c $i 6"; done; done
    for i in 0 1 2 3; do echo "best both true $i 4"; done
    for i in 0 1; do echo "best both image $i 2"; done
    for c in R A image; do for h in T1 FLAIR; do echo "two $h $c 0 1"; done; echo "ucd both $c 0 1"; done
    for c in R256 A256 R128 A128; do echo "two both $c 0 1"; done
} | xargs -P 8 -L 1 bash -c 'one "$@"' _
echo "$(date '+%F %T') every part is done"
python "$P" join "$O/result.json" --parts "$O/parts" --measures "$D/stage304/quick/measures.json" --ref281 "$A/stage281/score.json" \
    --refq "$A/stage304/quick/result.json" --refw "$A/stage304/widths/result.json" > "$O/logs/join.log" 2>&1
n=$(cat "$O/result.json" "$O"/logs/*.log | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true)
[ "$n" = 0 ] || { echo "REFUSED: the outputs hold a subject ID ($n lines)"; exit 3; }
python "$P" rule "$O/result.json" --out "$O/rule.txt"
echo "$(date '+%F %T') bias test DONE"

#!/bin/bash
# Stage 336's scoring (rules in causal/stage336/NOTES.md, 24 Dec 2026): one CPU job, saved codes only, nothing is trained.
# Writes adni/stage336/ (group results only); refuses if a result or log holds a subject ID. May be started again after the
# scheduler has moved it: a finished part is not done again. Stage 315's job_score.sh, adapted. The S336_ settings are for the trial.
#   bash out/burden_feasibility_20261102/stage336/job_s336.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
export D=out/burden_feasibility_20261102
export A=$D/adni
export O=$A/stage336
mkdir -p "$O/logs" "$O/parts"
trap 'c=$?; echo "$(date "+%F %T") $(hostname) exit $c" >> "$O/logs/exits.txt"' EXIT
[ ! -e "$O/score.json" ] || { echo "REFUSED: $O/score.json already exists"; exit 2; }
check() { # FILE SHA
    [ "$(sha256sum "$1" | cut -c1-12)" = "$2" ] || { echo "REFUSED: $1 is not the checked $2"; exit 2; }
}
#PINS
check $D/stage336/score336.py 97ae695a302a
check $D/stage336/swap336.py 85f6c1dcb4f5
check $D/stage315/score/score315.py c9c9482b15ed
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
#END PINS
#CODES
check $A/stage290/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_aeenc5_scanonly_s42_step16k.npz 8692c5af8675
check $A/stage290/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_aeenc5_scanonly_s1_step10k.npz 2a2a2f66e123
check $A/stage290/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_aeenc5_scanonly_s2_step12k.npz 3a5f6d91ff55
check $A/stage313/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_aerecon5_scanonly_s42_step4000.npz 83f96bc4f49a
check $A/stage313/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_aerecon5_scanonly_s1_step2000.npz 96db672404e1
check $A/stage313/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_aerecon5_scanonly_s2_step4000.npz a3799a0ed350
check $A/stage313/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_aerecon5_scanonly_s42_step16000.npz c4cc77fb4f26
check $A/stage313/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_aerecon5_scanonly_s1_step10000.npz 5c6fc88bea08
check $A/stage313/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_aerecon5_scanonly_s2_step12000.npz 114819a51d38
check $A/stage313/exports/adni_n4_192_codebatch_predict0_c256_20k_j3_aeenc5_scanonly_s42_step12000.npz 13892bf1e4fc
check $A/stage313/exports/adni_n4_192_codebatch_predict0_c256_20k_j3_aeenc5_scanonly_s1_step10000.npz 78e31ed38bcb
check $A/stage313/exports/adni_n4_192_codebatch_predict0_c256_20k_j3_aeenc5_scanonly_s2_step20000.npz a1a6fbe8ad27
check $A/stage315/exports/adni_n4_192_codebatch_predict0_c256_20k_j3_aerecon5_scanonly_s42_step6000.npz e7df25936b63
check $A/stage315/exports/adni_n4_192_codebatch_predict0_c256_20k_j3_aerecon5_scanonly_s1_step4000.npz e4bd18bebe23
check $A/stage315/exports/adni_n4_192_codebatch_predict0_c256_20k_j3_aerecon5_scanonly_s2_step4000.npz 01077b37c30a
check $A/stage315/exports/adni_n4_192_codebatch_predict0_c256_20k_j3_aerecon5_scanonly_s42_step12000.npz 4eb90d8d681a
check $A/stage315/exports/adni_n4_192_codebatch_predict0_c256_20k_j3_aerecon5_scanonly_s1_step10000.npz 38ae16c55a51
check $A/stage315/exports/adni_n4_192_codebatch_predict0_c256_20k_j3_aerecon5_scanonly_s2_step20000.npz e7d2f3f4760d
check $A/stage313/exports/adni_n4_192_codebatch_predict0_c128_20k_j3_aeenc5_scanonly_s42_step14000.npz 6a7418976273
check $A/stage313/exports/adni_n4_192_codebatch_predict0_c128_20k_j3_aeenc5_scanonly_s1_step18000.npz 6d74cdfe2247
check $A/stage313/exports/adni_n4_192_codebatch_predict0_c128_20k_j3_aeenc5_scanonly_s2_step16000.npz 83a4dd1c3e74
check $A/stage315/exports/adni_n4_192_codebatch_predict0_c128_20k_j3_aerecon5_scanonly_s42_step6000.npz f5c80f50834f
check $A/stage315/exports/adni_n4_192_codebatch_predict0_c128_20k_j3_aerecon5_scanonly_s1_step6000.npz d6d5922a195c
check $A/stage315/exports/adni_n4_192_codebatch_predict0_c128_20k_j3_aerecon5_scanonly_s2_step6000.npz b1f67010374a
check $A/stage315/exports/adni_n4_192_codebatch_predict0_c128_20k_j3_aerecon5_scanonly_s42_step14000.npz e9d8455d74c7
check $A/stage315/exports/adni_n4_192_codebatch_predict0_c128_20k_j3_aerecon5_scanonly_s1_step18000.npz 6f9f9bb397eb
check $A/stage315/exports/adni_n4_192_codebatch_predict0_c128_20k_j3_aerecon5_scanonly_s2_step16000.npz c4f36c2fd7c0
check $A/stage313/exports/adni_n4_192_codebatch_predict0_c64_20k_j3_aeenc5_scanonly_s42_step12000.npz 93ecb8a9d59e
check $A/stage313/exports/adni_n4_192_codebatch_predict0_c64_20k_j3_aeenc5_scanonly_s1_step18000.npz 568861875e69
check $A/stage313/exports/adni_n4_192_codebatch_predict0_c64_20k_j3_aeenc5_scanonly_s2_step20000.npz 60c2195701a5
check $A/stage315/exports/adni_n4_192_codebatch_predict0_c64_20k_j3_aerecon5_scanonly_s42_step6000.npz faede98978d2
check $A/stage315/exports/adni_n4_192_codebatch_predict0_c64_20k_j3_aerecon5_scanonly_s1_step4000.npz 34278d278c43
check $A/stage315/exports/adni_n4_192_codebatch_predict0_c64_20k_j3_aerecon5_scanonly_s2_step6000.npz 34639a3c3015
check $A/stage315/exports/adni_n4_192_codebatch_predict0_c64_20k_j3_aerecon5_scanonly_s42_step12000.npz 62718a81e018
check $A/stage315/exports/adni_n4_192_codebatch_predict0_c64_20k_j3_aerecon5_scanonly_s1_step18000.npz b3fc649986e6
check $A/stage315/exports/adni_n4_192_codebatch_predict0_c64_20k_j3_aerecon5_scanonly_s2_step20000.npz 28dc0f44e051
#END CODES
for k in R1 P1 P1t; do for h in T1 FLAIR; do
    [ -s "$A/stage313/score/parts/read_${k}_$h.npz" ] || { echo "REFUSED: stage 313's read of $k ($h) is missing"; exit 2; }
done; done
MAIN=$D/stage336:$D/stage315/score:$D/stage313/score:$D/stage311:$D/stage309:$D/stage304/quick:$D/stage291:$D/stage287:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D:out/regional_pilot_20261028/shim:.:$D/stage222
export PYTHONPATH=$MAIN PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1
export RUN_WITH=${S336_RUN:-$D/stage336/score336.py}
echo "$(date '+%F %T') stage 336 scoring on $(hostname), $(nproc) CPUs"
python - <<'PY'
import importlib

want = {"score336": "stage336", "swap336": "stage336", "score313": "stage313", "score315": "stage315", "both304": "stage304", "core281": "stage281", "score281": "stage281",
        "score260": "stage260", "adni_anchors": "stage187", "own_parts": "stage187", "code_to_code": "stage187", "panel_check": "stage90"}
for m, d in want.items():
    f = importlib.import_module(m).__file__
    assert f"/{d}/" in f, (m, f)
print("modules from", sorted(set(want.values())))
PY
CODE=$(cat $D/stage336/score336.py $D/stage336/swap336.py | sha256sum | cut -c1-12)
export CODE
one() { # KIND THREADS
    local kind=$1 threads=$2 t0 mark="$O/parts/.done_$1"; t0=$(date +%s)
    if [ "$(cat "$mark" 2> /dev/null)" = "$CODE" ]; then echo "$(date '+%F %T') $kind was done before the job was moved"; return 0; fi
    rm -f "$O/parts/read_$kind.npz"
    OMP_NUM_THREADS=$threads OPENBLAS_NUM_THREADS=$threads MKL_NUM_THREADS=$threads THREADS=$threads \
        python "$RUN_WITH" read "$O/parts/read_$kind.npz" --kind "$kind" --adni "$A" --bank2 "$A/bank_n4_96" \
        --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" --manifest "$A/bank_n4_64/manifest.csv" \
        > "$O/logs/read_$kind.log" 2>&1 || {
        rm -f "$O/parts/read_$kind.npz"; echo "$(date '+%F %T') FAILED $kind"
        [ "$kind" = image ]; return; }  # described only: the rest does not wait for it
    echo "$CODE" > "$mark"
    echo "$(date '+%F %T') $kind done in $(( $(date +%s) - t0 )) s"
}
export -f one
failed=0
printf '%s\n' ${S336_KINDS:-R1 P1 P1t R256 P256 P256t R128 P128 P128t R64 P64 P64t image} | xargs -P "${S336_PAR:-6}" -I {} bash -c "one {} ${S336_THREADS:-4}" || failed=1
[ "$failed" = 0 ] || { echo "a part failed: see the logs"; exit 1; }
python "$RUN_WITH" join "$O/score.json" --parts "$O/parts" --adni "$A" > "$O/logs/join.log" 2>&1 || { echo "the parts were not joined"; exit 1; }
n=$(cat "$O/score.json" "$O"/logs/*.log | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true)
[ "$n" = 0 ] || { rm -f "$O/score.json"; echo "REFUSED: the outputs hold a subject ID ($n lines)"; exit 3; }
echo "$(date '+%F %T') stage 336 scoring DONE"

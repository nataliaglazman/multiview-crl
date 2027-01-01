#!/bin/bash
# Stage 346 (rules in causal/stage346/NOTES.md): one CPU job that fits the readers of stage 338's saved codes on 25 to 710 people. No training,
# no exports. Writes adni/stage346/ (group results only); refuses if a result or log holds a subject ID. May be started again after the
# scheduler has moved it: a finished part is not done again. Stage 338's job_test338.sh, adapted. The S346_ settings are for the trial.
#   bash out/burden_feasibility_20261102/stage346/job_s346.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
export D=out/burden_feasibility_20261102
export A=$D/adni
export O=$A/stage346
mkdir -p "$O/logs" "$O/parts"
trap 'c=$?; echo "$(date "+%F %T") $(hostname) exit $c" >> "$O/logs/exits.txt"' EXIT
[ ! -e "$O/score.json" ] || { echo "REFUSED: $O/score.json already exists"; exit 2; }
check() { # FILE SHA
    [ "$(sha256sum "$1" | cut -c1-12)" = "$2" ] || { echo "REFUSED: $1 is not the checked $2"; exit 2; }
}
#PINS
check $D/stage346/few.py bda35fa6eb79
check $D/stage346/score346.py 6fe542cbf83a
check $D/stage338/test338.py 7a7b7168a220
check $D/stage338/score338.py 6a60e5db85c0
check $D/stage338/pairs.py 210bb116503f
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
check $A/stage313/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_aerecon5_scanonly_s42_step16000.npz c4cc77fb4f26
check $A/stage313/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_aerecon5_scanonly_s1_step10000.npz 5c6fc88bea08
check $A/stage313/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_aerecon5_scanonly_s2_step12000.npz 114819a51d38
check $A/stage338/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_aeenc5_scanonly_s3_step16000.npz 34791dc633f3
check $A/stage338/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_aeenc5_scanonly_s3_untrained.npz 1de1c18422ab
check $A/stage338/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_aeenc5_scanonly_s4_step12000.npz f486cf66ec7a
check $A/stage338/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_aeenc5_scanonly_s4_untrained.npz 44a380c8221f
check $A/stage338/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_aeenc5_scanonly_s5_step16000.npz f4927640d339
check $A/stage338/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_aeenc5_scanonly_s5_untrained.npz 534a8a03e9ae
check $A/stage338/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_aerecon5_scanonly_s3_step16000.npz 9dca23a00d15
check $A/stage338/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_aerecon5_scanonly_s3_step4000.npz 2b51f28196e9
check $A/stage338/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_aerecon5_scanonly_s4_step12000.npz 8259e44bc11a
check $A/stage338/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_aerecon5_scanonly_s4_step4000.npz 0461893b19ec
check $A/stage338/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_aerecon5_scanonly_s5_step16000.npz c73e7cc31f89
check $A/stage338/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_aerecon5_scanonly_s5_step2000.npz 576f0f9fb101
check $A/stage338/stops/P_s3.txt ce3238bf8881
check $A/stage338/stops/P_s4.txt ce3238bf8881
check $A/stage338/stops/P_s5.txt 1d8fa3c8ab49
check $A/stage338/stops/R_s3.txt b4addf3d7234
check $A/stage338/stops/R_s4.txt cc9f23a77ece
check $A/stage338/stops/R_s5.txt b4addf3d7234
check $A/stage338/test/score.json 0a2311c36c16
check $A/stage336/score.json 213210a9edeb
#END CODES
for f in stage336/score.json stage338/test/score.json; do [ -s "$A/$f" ] || { echo "REFUSED: $A/$f is missing"; exit 2; }; done
MAIN=$D/stage346:$D/stage338:$D/stage336:$D/stage315/score:$D/stage313/score:$D/stage311:$D/stage309:$D/stage304/quick:$D/stage291:$D/stage287:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D:out/regional_pilot_20261028/shim:.:$D/stage222
export PYTHONPATH=$MAIN PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1
export RUN_WITH=${S346_RUN:-$D/stage346/score346.py}
echo "$(date '+%F %T') stage 346 on $(hostname), $(nproc) CPUs"
python - <<'PY'
import importlib

want = {"few": "stage346", "score346": "stage346", "test338": "stage338", "score338": "stage338", "pairs": "stage338", "swap336": "stage336", "score313": "stage313", "score315": "stage315", "both304": "stage304", "core281": "stage281", "score281": "stage281",
        "score260": "stage260", "adni_anchors": "stage187", "own_parts": "stage187", "code_to_code": "stage187", "panel_check": "stage90"}
for m, d in want.items():
    f = importlib.import_module(m).__file__
    assert f"/{d}/" in f, (m, f)
print("modules from", sorted(set(want.values())))
PY
CODE=$(cat $D/stage346/few.py $D/stage346/score346.py $D/stage338/test338.py $D/stage338/score338.py $D/stage338/pairs.py $D/stage336/swap336.py | sha256sum | cut -c1-12)
export CODE
one() { # KIND THREADS
    local kind=$1 threads=$2 t0 mark="$O/parts/.done_$1"; t0=$(date +%s)
    if [ "$(cat "$mark" 2> /dev/null)" = "$CODE" ]; then echo "$(date '+%F %T') $kind was done before the job was moved"; return 0; fi
    rm -f "$O/parts/read_$kind.npz"
    OMP_NUM_THREADS=$threads OPENBLAS_NUM_THREADS=$threads MKL_NUM_THREADS=$threads THREADS=$threads \
        python "$RUN_WITH" read "$O/parts/read_$kind.npz" --kind "$kind" --adni "$A" \
        --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" --manifest "$A/bank_n4_64/manifest.csv" \
        > "$O/logs/read_$kind.log" 2>&1 || {
        rm -f "$O/parts/read_$kind.npz"; echo "$(date '+%F %T') FAILED $kind"; return 1; }
    echo "$CODE" > "$mark"
    echo "$(date '+%F %T') $kind done in $(( $(date +%s) - t0 )) s"
}
export -f one
failed=0
printf '%s\n' ${S346_KINDS:-R P R1 P1t Pown U} | xargs -P "${S346_PAR:-4}" -I {} bash -c "one {} ${S346_THREADS:-8}" || failed=1
[ "$failed" = 0 ] || { echo "a part failed: see the logs"; exit 1; }
python "$RUN_WITH" join "$O/score.json" --parts "$O/parts" --adni "$A" > "$O/logs/join.log" 2>&1 || { echo "the parts were not joined"; exit 1; }
n=$(cat "$O/score.json" "$O"/logs/*.log | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true)
[ "$n" = 0 ] || { rm -f "$O/score.json"; echo "REFUSED: the outputs hold a subject ID ($n lines)"; exit 3; }
echo "$(date '+%F %T') stage 346 DONE"

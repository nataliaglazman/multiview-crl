#!/bin/bash
# Stage 338's test (rules in causal/stage338/NOTES.md, approved 25 Dec 2026): one CPU job for the six new runs. It is submitted while they
# train and waits for them with a small request, so nothing depends on a login or a laptop. Then: the missing exports, the scores.
# Writes adni/stage338/test/ (group results only); refuses if a result or log holds a subject ID. May be started again after the
# scheduler has moved it: a finished part is not done again. Stage 315's job_score.sh, adapted. The S338_ settings are for the trial.
#   bash out/burden_feasibility_20261102/stage338/job_test338.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
export D=out/burden_feasibility_20261102
export A=$D/adni
export X=$A/stage338
export O=$X/test
mkdir -p "$O/logs" "$O/parts"
trap 'c=$?; echo "$(date "+%F %T") $(hostname) exit $c" >> "$O/logs/exits.txt"' EXIT
[ ! -e "$O/score.json" ] || { echo "REFUSED: $O/score.json already exists"; exit 2; }
check() { # FILE SHA
    [ "$(sha256sum "$1" | cut -c1-12)" = "$2" ] || { echo "REFUSED: $1 is not the checked $2"; exit 2; }
}
#PINS
check $D/stage338/test338.py 7a7b7168a220
check $D/stage338/score338.py 6a60e5db85c0
check $D/stage338/pairs.py 210bb116503f
check $D/stage338/export338.sh fa7d96fb8fbd
check $D/stage338/untrained338.py 24780f61f2c6
check $D/stage336/swap336.py 85f6c1dcb4f5
check $D/stage276/warm.py 7722db0a2a5e
check $D/stage276/export276.py 1e1537ea7743
check $D/stage90/adni_width.py 04369a9e05ec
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
check $A/stage313/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_aerecon5_scanonly_s42_step4000.npz 83f96bc4f49a
check $A/stage313/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_aerecon5_scanonly_s1_step2000.npz 96db672404e1
check $A/stage313/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_aerecon5_scanonly_s2_step4000.npz a3799a0ed350
#END CODES
[ -s "$A/stage336/score.json" ] || { echo "REFUSED: stage 336's result is missing"; exit 2; }
for i in $(seq 720); do  # up to 60 hours
    n=$(find "$X" -maxdepth 1 -name "DONE_[RP]_s[345]" | wc -l)
    [ "$n" = 6 ] && break
    sleep 300
done
[ "$n" = 6 ] || { echo "REFUSED: only $n of the six runs are done"; exit 1; }
echo "$(date '+%F %T') all six runs are done"
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 THREADS=16
NAME=adni_n4_192_codebatch_predict0_c512_20k_j3
for s in 3 4 5; do
    bash $D/stage338/export338.sh ${NAME}_aeenc5_scanonly_s$s "$(cat "$X/stops/R_s$s.txt")"
    for t in R P; do bash $D/stage338/export338.sh ${NAME}_aerecon5_scanonly_s$s "$(cat "$X/stops/${t}_s$s.txt")"; done
    u=${NAME}_aeenc5_scanonly_s${s}_untrained
    if [ ! -e "$X/exports/$u.npz" ]; then  # described only: the rest does not wait for it
        mkdir -p "$X/ckpt/$u"; cp "$A/runs/${NAME}_aeenc5_scanonly_s$s/report.json" "$X/ckpt/$u/report.json"
        PYTHONPATH=$D/stage338:$D/stage276:$D/stage90:$D:out/regional_pilot_20261028/shim:. \
            python $D/stage338/untrained338.py "$X/exports" "$X/ckpt/$u" >> "$X/logs/export_$u.log" 2>&1 || echo "no untrained export for seed $s"
    fi
done
echo "$(date '+%F %T') exports ready"
MAIN=$D/stage338:$D/stage336:$D/stage315/score:$D/stage313/score:$D/stage311:$D/stage309:$D/stage304/quick:$D/stage291:$D/stage287:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D:out/regional_pilot_20261028/shim:.:$D/stage222
export PYTHONPATH=$MAIN PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1
export RUN_WITH=${S338_RUN:-$D/stage338/test338.py}
echo "$(date '+%F %T') stage 338 test on $(hostname), $(nproc) CPUs"
python - <<'PY'
import importlib

want = {"test338": "stage338", "score338": "stage338", "pairs": "stage338", "swap336": "stage336", "score313": "stage313", "score315": "stage315", "both304": "stage304", "core281": "stage281", "score281": "stage281",
        "score260": "stage260", "adni_anchors": "stage187", "own_parts": "stage187", "code_to_code": "stage187", "panel_check": "stage90"}
for m, d in want.items():
    f = importlib.import_module(m).__file__
    assert f"/{d}/" in f, (m, f)
print("modules from", sorted(set(want.values())))
PY
CODE=$(cat $D/stage338/test338.py $D/stage338/score338.py $D/stage338/pairs.py $D/stage336/swap336.py | sha256sum | cut -c1-12)
export CODE
one() { # KIND THREADS
    local kind=$1 threads=$2 t0 mark="$O/parts/.done_$1"; t0=$(date +%s)
    if [ "$(cat "$mark" 2> /dev/null)" = "$CODE" ]; then echo "$(date '+%F %T') $kind was done before the job was moved"; return 0; fi
    rm -f "$O/parts/read_$kind.npz"
    OMP_NUM_THREADS=$threads OPENBLAS_NUM_THREADS=$threads MKL_NUM_THREADS=$threads THREADS=$threads \
        python "$RUN_WITH" read "$O/parts/read_$kind.npz" --kind "$kind" --adni "$A" \
        --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" --manifest "$A/bank_n4_64/manifest.csv" \
        > "$O/logs/read_$kind.log" 2>&1 || {
        rm -f "$O/parts/read_$kind.npz"; echo "$(date '+%F %T') FAILED $kind"; [ "$kind" = U ]; return; }
    echo "$CODE" > "$mark"
    echo "$(date '+%F %T') $kind done in $(( $(date +%s) - t0 )) s"
}
export -f one
failed=0
printf '%s\n' ${S338_KINDS:-R P Pown U} | xargs -P "${S338_PAR:-4}" -I {} bash -c "one {} ${S338_THREADS:-8}" || failed=1
[ "$failed" = 0 ] || { echo "a part failed: see the logs"; exit 1; }
python "$RUN_WITH" join "$O/score.json" --parts "$O/parts" --adni "$A" > "$O/logs/join.log" 2>&1 || { echo "the parts were not joined"; exit 1; }
n=$(cat "$O/score.json" "$O"/logs/*.log | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true)
[ "$n" = 0 ] || { rm -f "$O/score.json"; echo "REFUSED: the outputs hold a subject ID ($n lines)"; exit 3; }
echo "$(date '+%F %T') stage 338 test DONE"

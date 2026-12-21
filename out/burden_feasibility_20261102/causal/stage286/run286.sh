#!/bin/bash
# Stage 286 on the PC (rules in causal/stage286/NOTES.md, written 21 Dec 08:32 before any result). Run detached; the
# PID goes to run.pid.
#   train: waits for stage 284's training (another session's; its train284.sh PID, read only), then G128: stage 277's
#          E10 command with --content-units 128, seeds 166-170, five side by side (THREADS 3 each); a run whose log ends
#          in DONE is skipped.
#   score: waits while another scoring runs on the PC; bundles each G128 run (trained and untrained, stage 277's
#          bundle277.py); writes the regional chart files (stage 275's, and stage 285's when its exports exist); reads
#          every arm in one call (read286.py, stage 96's readout); rules286.py -> run/rules.txt.
#   bash causal/stage286/run286.sh [train] [score]      # default: both
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage286
echo $$ > $S/run.pid
PY=$HOME/miniconda3/envs/monai_env/bin/python
BASE=$D:out/regional_pilot_20261028/shim:.
WARM=$D/causal/stage267/warm.py
P=ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_codebatch_predict0
SEEDS="166 167 168 169 170"
steps=("$@"); [ ${#steps[@]} -gt 0 ] || steps=(train score)
for step in "${steps[@]}"; do
case $step in
train)
    [ "$(sha256sum $WARM | cut -c1-12)" = cee2a4d38d02 ] || { echo "stage 267's warm.py changed"; exit 1; }
    W=$(cat $D/causal/stage284/train.pid 2> /dev/null)
    while [ -n "$W" ] && [ -r /proc/$W/cmdline ] && grep -qa train284 /proc/$W/cmdline; do
        echo "$(date '+%F %T') waiting for stage 284's training (PID $W)"; sleep 600
    done
    export PYTHONPATH=$BASE PYTHONUNBUFFERED=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3
    gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
    for s in $SEEDS; do
        n=${P}_c128_20k_s$s
        if grep -qx DONE $D/logs/$n.log 2> /dev/null; then echo "skip $n (done)"; continue; fi
        rm -rf "${D:?}/runs/$n"
        cmd=("$PY" "$WARM" $D/bank_causal_nofield_fixedpos "$D/runs/$n" cold 20000 2000 --pool tail --t1key t1_04
             --backbone ae --cut-residual --code-batches 500 --code-neighbours 31 --jitter 2 --rotate 3 --patch-weight 0
             --contrastive-loss-type infonce --predict-weight 0 --content-units 128 --seed "$s")
        echo "$(date '+%F %T') start $n"
        { echo "$(date '+%F %T') $n on $(hostname) ($gpu): stage 286, warm.py cee2a4d38d02, ${cmd[*]:1}"; "${cmd[@]}"; } \
            > $D/logs/$n.log 2>&1 &
    done
    wait
    for s in $SEEDS; do
        n=${P}_c128_20k_s$s
        grep -qx DONE $D/logs/$n.log || { echo "$(date '+%F %T') NOT FINISHED: $n"; exit 1; }
    done
    echo "$(date '+%F %T') G128 trained"
    ;;
score)
    TOOLS='chart_check\.py|causal_bundle\.py|pool_check\.py|panel_check\.py|tabular_benchmark|nonlinear_complete\.py|style_audit\.py|reads275\.py|run271\.py|score2[0-9][0-9]\.py'
    while grep -qE "$TOOLS" <<< "$(ps -C python,python3 -o args=)"; do
        echo "$(date '+%F %T') another scoring is running on the PC; waiting"; sleep 300
    done
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    codes=()
    for s in $SEEDS; do
        n=${P}_c128_20k_s$s
        if [ -f $D/runs/$n/model.pt ]; then
            for kind in trained untrained; do
                if [ $kind = trained ]; then out=$S/bundles/$n.npz; else out=$S/bundles/$n.floor.npz; fi
                if [ ! -f $out ]; then
                    PYTHONPATH=$D/causal/stage267:$BASE OMP_NUM_THREADS=4 $PY $D/causal/stage277/bundle277.py $D/runs/$n $out \
                        $([ $kind = untrained ] && echo --untrained) > $S/logs/bundle_${kind}_s$s.log 2>&1 \
                        || { echo "FAILED: bundle $kind s$s"; exit 1; }
                fi
            done
            codes+=("g128_s$s=$S/bundles/$n.npz" "fg128_s$s=$S/bundles/$n.floor.npz")
        fi
    done
    for s in 66 67 68 69 70 71 72 73 74 75; do codes+=("g10_s$s=$D/causal/${P}_c10_20k_s$s.npz"); done
    for arm in 275 285; do
        if [ -f $D/causal/stage$arm/inputs/codes_s170.npz ] && [ -f $D/causal/stage$arm/inputs/codes_untrained_s170.npz ]; then
            [ -f $S/codes/r${arm}_s170.npz ] || PYTHONPATH=$BASE $PY $S/read286.py regional $D/causal/stage$arm/inputs $S/codes r$arm
            [ -f $S/codes/fr${arm}_s170.npz ] || PYTHONPATH=$BASE $PY $S/read286.py regional $D/causal/stage$arm/inputs $S/codes fr$arm --untrained
            for s in $SEEDS; do codes+=("r${arm}_s$s=$S/codes/r${arm}_s$s.npz" "fr${arm}_s$s=$S/codes/fr${arm}_s$s.npz"); done
        fi
    done
    REF=$D/causal/ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1_c8_20k_a100_s6.npz
    echo "$(date '+%F %T') reading ${#codes[@]} codes"
    PYTHONPATH=$BASE $PY $S/read286.py read $S/run/reads.json --refs $REF --codes "${codes[@]}" --jobs 12 \
        > $S/logs/reads.txt 2>&1 || { echo "FAILED: reads"; exit 1; }
    PYTHONPATH=$BASE $PY $S/rules286.py $S/run/reads.json --logs $D/logs --summary $S/run/rules.txt > /dev/null \
        || { echo "FAILED: rules"; exit 1; }
    echo "$(date '+%F %T') STAGE 286 SCORED"
    ;;
*) echo "unknown step $step"; exit 1 ;;
esac
done

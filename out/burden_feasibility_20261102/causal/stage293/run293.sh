#!/bin/bash
# Stage 293 on the PC (rules in causal/stage293/NOTES.md, written 21 Dec 13:56 before any result). Run detached; the
# PID goes to run.pid.
#   train: waits for stage 286's run286.sh (this session's; PID in causal/stage286/run.pid, read only) to end, checks
#          gate M, then Eg10's five runs side by side (THREADS 3 each), then Eg09's five; a run whose log ends in DONE
#          is skipped, and a run that did not finish is run once more.
#   score: waits while another scoring runs on the PC; bundles every run (trained and untrained, stage 277's
#          bundle277.py, unchanged); read293.py (the blocks and the swapped code); rules293.py -> run/rules.txt.
#   bash out/burden_feasibility_20261102/causal/stage293/run293.sh [train] [score]      # default: both
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage293
echo $$ > $S/run.pid
PY=$HOME/miniconda3/envs/monai_env/bin/python
BASE=$D:out/regional_pilot_20261028/shim:.
WARM=$D/causal/stage267/warm.py
P=ssl_aeenc_scanonly_t104_causal_nofield_fixedpos
SEEDS="166 167 168 169 170"
name() { if [ "$1" = eg10 ]; then echo "${P}_g10_codebatch_predict0_c8_20k_s$2"; else echo "${P}_g09_nb1999_codebatch_predict0_c8_20k_s$2"; fi; }
steps=("$@"); [ ${#steps[@]} -gt 0 ] || steps=(train score)
for step in "${steps[@]}"; do
case $step in
train)
    [ "$(sha256sum $WARM | cut -c1-12)" = cee2a4d38d02 ] || { echo "stage 267's warm.py changed"; exit 1; }
    W=$(cat $D/causal/stage286/run.pid 2> /dev/null)
    while [ -n "$W" ] && [ -r /proc/$W/cmdline ] && grep -qa run286 /proc/$W/cmdline; do
        echo "$(date '+%F %T') waiting for stage 286's run286.sh (PID $W)"; sleep 600
    done
    $PY $S/mask293.py check g09 g10 || { echo "gate M fails"; exit 1; }
    export PYTHONPATH=$BASE PYTHONUNBUFFERED=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3
    gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
    for attempt in 1 2; do
        for arm in eg10 eg09; do
            parcel=${arm#e}
            nb=31; [ $arm = eg09 ] && nb=1999
            for s in $SEEDS; do
                n=$(name $arm $s)
                if grep -qx DONE $D/logs/$n.log 2> /dev/null; then echo "skip $n (done)"; continue; fi
                [ $attempt = 2 ] && echo "$(date '+%F %T') running $n once more"
                rm -rf "${D:?}/runs/$n"
                cmd=("$PY" "$WARM" $D/bank_causal_nofield_fixedpos_$parcel "$D/runs/$n" cold 20000 2000 --pool tail
                     --t1key t1_04 --backbone ae --cut-residual --code-batches 500 --code-neighbours $nb --jitter 2 --rotate 3
                     --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 8 --seed "$s")
                echo "$(date '+%F %T') start $n"
                { echo "$(date '+%F %T') $n on $(hostname) ($gpu): stage 293, warm.py cee2a4d38d02, ${cmd[*]:1}"; "${cmd[@]}"; } \
                    > $D/logs/$n.log 2>&1 &
            done
            wait
        done
    done
    for arm in eg10 eg09; do
        for s in $SEEDS; do
            n=$(name $arm $s)
            grep -qx DONE $D/logs/$n.log || { echo "$(date '+%F %T') NOT FINISHED: $n"; exit 1; }
        done
    done
    echo "$(date '+%F %T') trained"
    ;;
score)
    TOOLS='chart_check\.py|causal_bundle\.py|pool_check\.py|panel_check\.py|tabular_benchmark|nonlinear_complete\.py|style_audit\.py|reads275\.py|run271\.py|score2[0-9][0-9]\.py|read286\.py'
    while grep -qE "$TOOLS" <<< "$(ps -C python,python3 -o args=)"; do
        echo "$(date '+%F %T') another scoring is running on the PC; waiting"; sleep 300
    done
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    mkdir -p $S/bundles $S/run $S/logs
    bundles=()
    for arm in eg10 eg09; do
        for s in $SEEDS; do
            n=$(name $arm $s)
            for kind in trained untrained; do
                if [ $kind = trained ]; then out=$S/bundles/$n.npz; label=${arm}_s$s; else out=$S/bundles/$n.floor.npz; label=f${arm}_s$s; fi
                if [ ! -f $out ]; then
                    PYTHONPATH=$D/causal/stage267:$BASE OMP_NUM_THREADS=4 $PY $D/causal/stage277/bundle277.py $D/runs/$n $out \
                        $([ $kind = untrained ] && echo --untrained) > $S/logs/bundle_${kind}_${arm}_s$s.log 2>&1 \
                        || { echo "FAILED: bundle $kind $arm s$s"; exit 1; }
                fi
                bundles+=("$label=$out")
            done
        done
    done
    echo "$(date '+%F %T') reading ${#bundles[@]} bundles"
    PYTHONPATH=$BASE $PY $S/read293.py $S/run/reads.json --bundles "${bundles[@]}" --swap-dir $S/codes --jobs 6 \
        > $S/logs/reads.txt 2>&1 || { echo "FAILED: reads"; exit 1; }
    PYTHONPATH=$BASE $PY $S/rules293.py $S/run/reads.json --logs $D/logs --summary $S/run/rules.txt > /dev/null \
        || { echo "FAILED: rules"; exit 1; }
    echo "$(date '+%F %T') STAGE 293 SCORED"
    ;;
*) echo "unknown step $step"; exit 1 ;;
esac
done

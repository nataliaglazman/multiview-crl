#!/bin/bash
# Stage 316 on Run:ai (rules: causal/stage316/NOTES.md on the PC, written 22 Dec before any code or result). One parcel and seed:
# stage 300's command (job300.sh) for 80,000 steps instead of 20,000, on the parcel's masked bank, by stage 301's copy of the
# trainer through its run_resumable.sh, so that a job Run:ai moves carries on from its last save (every 1,000 steps); every
# checkpoint is kept. Then codes316.py writes the codes at every 10,000 steps, and a done mark.
# A trainer that exits with an error exits this script with 1, so Run:ai starts it again from the last save; the third such
# error writes FAILED_... and exits 0, so that it does not repeat for ever. A killed trainer (a moved job) does not count.
#   bash out/burden_feasibility_20261102/stage316/job316.sh PARCEL SEED
# S316_* shorten a test (test_job316.sh); no job sets them.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 1
D=out/burden_feasibility_20261102
O=$D/stage316
PARCEL=${1:?usage: job316.sh PARCEL SEED}
SEED=${2:?usage: job316.sh PARCEL SEED}
case $PARCEL in g01 | g05 | g10 | g11) ;; *) echo "REFUSED: $PARCEL is not one of stage 316's parcels"; exit 0 ;; esac
case $SEED in 166 | 167 | 168) ;; *) echo "REFUSED: unsupported seed $SEED"; exit 0 ;; esac
STEPS=${S316_STEPS:-80000} EVERY=${S316_EVERY:-2000} SAVE=${S316_SAVE:-1000}
READ=${S316_READ:-10000 20000 30000 40000 50000 60000 70000 80000}
GPU=${S316_GPU:-Tesla V100-SXM2-32GB}
export PY=${PY:-python}
n=ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_${PARCEL}_codebatch_predict0_c8_80k_s$SEED
BANK=$D/bank_causal_nofield_fixedpos_$PARCEL
run=$D/runs/$n log=$D/logs/$n.log mark=${PARCEL}_s$SEED
mkdir -p $D/runs $D/logs $O/codes $O/logs $O/aside
if [ -e $O/DONE_$mark ]; then echo "$n is already done"; exit 0; fi
if [ -e $O/FAILED_$mark ]; then echo "$n failed three times; see $O/FAILED_$mark"; exit 0; fi

wrong() { echo "$(date '+%F %T') REFUSED: $*" | tee $O/FAILED_$mark; exit 0; }
sha() { sha256sum "$1" 2> /dev/null | cut -c1-12; }
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)
[ "$gpu" = "$GPU" ] || wrong "the GPU is $gpu, not stage 300's $GPU"
[ "$(sha $D/stage301/warm.py)" = 74919e5963e4 ] || wrong "stage301/warm.py is not 74919e5963e4"
[ "$(sha $D/stage301/run_resumable.sh)" = 66e1cef73170 ] || wrong "stage301/run_resumable.sh is not 66e1cef73170"
[ "$(sha $D/stage301/resume301.py)" = da1d4f253b04 ] || wrong "stage301/resume301.py is not da1d4f253b04"
[ "$(sha $D/stage267/warm.py)" = cee2a4d38d02 ] || wrong "stage267/warm.py is not cee2a4d38d02"
cmp -s $BANK/manifest.json $O/banks/manifest_$PARCEL.json || wrong "$BANK's manifest is not the PC's"
for f in train val test; do
    for v in t1_04 flair vox zc cells; do [ -e $BANK/${f}_$v.npy ] || wrong "$BANK lacks ${f}_$v.npy"; done
done

error() { # WHAT STATUS: count it; the third ends the job
    if [ "$2" -ge 128 ]; then echo "$(date '+%F %T') $n: $1 was killed (status $2); the next start carries on"; exit 1; fi
    echo "$(date '+%F %T') $1 exited with status $2 on $(hostname)" >> $O/logs/errors_$mark.txt
    k=$(wc -l < $O/logs/errors_$mark.txt)
    echo "$(date '+%F %T') $n: $1 exited with status $2 (error $k of 3)"
    if [ "$k" -ge 3 ]; then cp $O/logs/errors_$mark.txt $O/FAILED_$mark; exit 0; fi
    exit 1
}

export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
echo "$(date '+%F %T') start $n on $(hostname) ($gpu)"
cmd=($PY $D/stage301/warm.py $BANK $run cold $STEPS $EVERY --pool tail --t1key t1_04 --backbone ae --cut-residual
     --code-batches 500 --code-neighbours 31 --jitter 2 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce
     --predict-weight 0 --content-units 8 --seed $SEED --keep-checkpoints --resume-every $SAVE)
HEADER="$(date '+%F %T') $n on $(hostname) ($gpu): stage 316, stage 301's warm.py 74919e5963e4, ${cmd[*]:1}" \
    PYTHONPATH=$D:out/regional_pilot_20261028/shim:. bash $D/stage301/run_resumable.sh $log $run $O/aside -- "${cmd[@]}"
status=$?
if ! grep -qax DONE $log; then [ $status = 0 ] && status=1; error "the trainer" $status; fi
PYTHONPATH=$D/stage267:$D:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=4 \
    $PY $O/codes316.py $run $O/codes/${PARCEL}_s$SEED.npz $READ > $O/logs/codes_$mark.log 2>&1
status=$?
[ $status = 0 ] || error "codes316.py" $status
echo "$(date '+%F %T') $n $(sha256sum $O/codes/${PARCEL}_s$SEED.npz | cut -c1-12)" > $O/DONE_$mark
echo "$(date '+%F %T') $n DONE"
exit 0

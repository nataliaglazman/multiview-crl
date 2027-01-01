#!/bin/bash
# Stage 326 on Run:ai (rules: causal/stage326/NOTES.md on the PC; 50,000 steps since 23 Dec 12:05): one region, one kind of batches, one
# seed. Stage 316's job316.sh for this stage: stage 301's copy of the trainer (74919e5963e4) through its run_resumable.sh, so a job
# that Run:ai moves goes on from its last save (every 1,000 steps); a network is kept every 2,000 steps. Then codes326.py writes the codes
# at steps 10,000 to 50,000 and of the untrained network, and a done mark is set.
# A trainer that ends with an error makes this script end with 1, so Run:ai starts it again from the last save; the third such error
# writes FAILED_... and ends with 0, so that it does not repeat for ever. A trainer that was killed (a moved job) does not count.
#   bash out/burden_feasibility_20261102/stage326/job326.sh TAG REGION KIND SEED     (s326a20 g00-g15 alike|random 6-10)
# S326_* shorten a test; no job sets them.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 1
D=out/burden_feasibility_20261102
O=$D/stage326
TAG=${1:?TAG REGION KIND SEED} REGION=${2:?REGION} KIND=${3:?KIND} SEED=${4:?SEED}
case $TAG in s326a40 | s326a20 | s326a10) ;; *) echo "REFUSED: unknown bank $TAG"; exit 0 ;; esac
case $REGION in g0[0-9] | g1[0-5]) ;; *) echo "REFUSED: unknown region $REGION"; exit 0 ;; esac
case $KIND in alike) NB=31 r= ;; random) NB=1999 r=_nb1999 ;; *) echo "REFUSED: unknown batches $KIND"; exit 0 ;; esac
case $SEED in 6 | 7 | 8 | 9 | 10) ;; *) echo "REFUSED: seed $SEED"; exit 0 ;; esac
STEPS=${S326_STEPS:-50000} EVERY=${S326_EVERY:-2000} SAVE=${S326_SAVE:-1000}
READ=${S326_CODES:-10000 20000 30000 40000 50000}
export PY=${PY:-python}
n=ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_${TAG}_${REGION}${r}_codebatch_predict0_c8_50k_s$SEED
mark=${TAG}_${REGION}_${KIND}_s$SEED
BANK=$D/bank_causal_nofield_fixedpos_${TAG}_$REGION
run=$D/runs/$n log=$D/logs/$n.log
mkdir -p $D/runs $D/logs $O/bundles $O/logs $O/aside
if [ -e $O/DONE_$mark ]; then echo "$n is already done"; exit 0; fi
if [ -e $O/FAILED_$mark ]; then echo "$n failed three times or was refused; see $O/FAILED_$mark"; exit 0; fi

wrong() { echo "$(date '+%F %T') REFUSED: $*" | tee $O/FAILED_$mark; exit 0; }
while read -r want file; do
    [ "$(sha256sum "$D/$file" 2> /dev/null | cut -c1-12)" = "$want" ] || wrong "$file is not $want"
done <<< "74919e5963e4 stage301/warm.py
66e1cef73170 stage301/run_resumable.sh
da1d4f253b04 stage301/resume301.py
cee2a4d38d02 stage267/warm.py
5d61926d4a48 stage277/bundle277.py"
cmp -s $BANK/manifest.json $O/banks/manifest_${TAG}_$REGION.json || wrong "$BANK's manifest is not the PC's"
for f in train val test; do
    for v in t1_04 flair; do [ -f $BANK/${f}_$v.npy ] || wrong "$BANK lacks ${f}_$v.npy"; done
    for v in vox zc cells; do [ -L $BANK/${f}_$v.npy ] && [ -e $BANK/${f}_$v.npy ] || wrong "$BANK/${f}_$v.npy is no working link"; done
done

error() { # WHAT STATUS: count it; the third ends the job
    if [ "$2" -ge 128 ]; then echo "$(date '+%F %T') $n: $1 was killed (status $2); the next start goes on"; exit 1; fi
    echo "$(date '+%F %T') $1 ended with status $2 on $(hostname)" >> $O/logs/errors_$mark.txt
    k=$(wc -l < $O/logs/errors_$mark.txt)
    echo "$(date '+%F %T') $n: $1 ended with status $2 (error $k of 3)"
    if [ "$k" -ge 3 ]; then cp $O/logs/errors_$mark.txt $O/FAILED_$mark; exit 0; fi
    exit 1
}

export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)
echo "$(date '+%F %T') start $n on $(hostname) ($gpu)"
cmd=("$PY" $D/stage301/warm.py $BANK $run cold $STEPS $EVERY --pool tail --t1key t1_04 --backbone ae --cut-residual
     --code-batches 500 --code-neighbours $NB --jitter 2 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce
     --predict-weight 0 --content-units 8 --seed $SEED --keep-checkpoints --resume-every $SAVE)
HEADER="$(date '+%F %T') $n on $(hostname) ($gpu): stage 326 on Run:ai, stage 301's warm.py 74919e5963e4, ${cmd[*]:1}" \
    PYTHONPATH=$D:out/regional_pilot_20261028/shim:. bash $D/stage301/run_resumable.sh $log $run $O/aside -- "${cmd[@]}"
status=$?
if ! grep -qax DONE $log; then [ $status = 0 ] && status=1; error "the trainer" $status; fi
PYTHONPATH=$D/stage267:$D:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=4 "$PY" $O/codes326.py $run $O/bundles $READ > $O/logs/codes_$mark.log 2>&1
status=$?
[ $status = 0 ] || error "codes326.py" $status
echo "$(date '+%F %T') $n $(ls $O/bundles/$n.*.npz | wc -l) codes" > $O/DONE_$mark
echo "$(date '+%F %T') $n DONE"
exit 0

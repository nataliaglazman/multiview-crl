#!/bin/bash
# Stage 293 training on Run:ai (rules in causal/stage293/NOTES.md, written 21 Dec 13:56 before any result; moved from
# the PC to Run:ai at the user's request on 21 Dec, before any run). One arm and seed: run293.sh's train command
# unchanged (stage 267's warm.py cee2a4d38d02 on the masked bank, 8 units), run from the cluster checkout's root with
# the PC's relative paths, so the run's recorded arguments are the PC's and the run and its log copy back as they are.
# A run Run:ai restarts (preemption or a crash) has a partial folder and no DONE file: it is moved aside, with its log,
# and trains again from step 0, so every run is uninterrupted (stage 288's job_train.sh does the same).
#   bash out/burden_feasibility_20261102/stage293/job293.sh ARM SEED      (ARM eg10 or eg09; SEED 166 to 170)
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
O=$D/stage293
ARM=${1:?usage: job293.sh ARM SEED}
SEED=${2:?usage: job293.sh ARM SEED}
P=ssl_aeenc_scanonly_t104_causal_nofield_fixedpos
case $ARM in
eg10) parcel=g10; nb=31; manifest=cadfaf5a82e9; n=${P}_g10_codebatch_predict0_c8_20k_s$SEED ;;
eg09) parcel=g09; nb=1999; manifest=9e4633580493; n=${P}_g09_nb1999_codebatch_predict0_c8_20k_s$SEED ;;
*) echo "REFUSED: unknown arm: $ARM"; exit 2 ;;
esac
case " 166 167 168 169 170 " in *" $SEED "*) ;; *) echo "REFUSED: unsupported seed: $SEED"; exit 2 ;; esac
WARM=$D/stage267/warm.py
BANK=$D/bank_causal_nofield_fixedpos_$parcel
[ "$(sha256sum $WARM | cut -c1-12)" = cee2a4d38d02 ] || { echo "REFUSED: $WARM is not stage 267's cee2a4d38d02"; exit 2; }
[ "$(sha256sum $BANK/manifest.json | cut -c1-12)" = $manifest ] || { echo "REFUSED: $BANK's manifest is not the PC's"; exit 2; }
for f in train val test; do
    for v in t1_04 flair; do test -f $BANK/${f}_$v.npy || { echo "REFUSED: $BANK lacks ${f}_$v.npy"; exit 2; }; done
    for v in vox zc cells; do test -L $BANK/${f}_$v.npy -a -e $BANK/${f}_$v.npy || { echo "REFUSED: $BANK/${f}_$v.npy"; exit 2; }; done
done
mkdir -p $D/runs $D/logs $O
if [ -e $O/DONE_${ARM}_s$SEED ]; then echo "$n is already done"; exit 0; fi
if [ -e $D/runs/$n ] || [ -e $D/logs/$n.log ]; then
    Q=$O/preempted/${n}_$(date +%m%d_%H%M%S)
    mkdir -p $Q
    for f in $D/runs/$n $D/logs/$n.log; do if [ -e $f ]; then mv $f $Q/; fi; done
    echo "$(date '+%F %T') $n had a partial run (preempted or crashed): moved to $Q; training again from step 0"
fi
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:. PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)
cmd=(python "$WARM" $BANK "$D/runs/$n" cold 20000 2000 --pool tail --t1key t1_04 --backbone ae --cut-residual
     --code-batches 500 --code-neighbours $nb --jitter 2 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce
     --predict-weight 0 --content-units 8 --seed "$SEED")
echo "$(date '+%F %T') start $n on $(hostname) ($gpu)"
{ echo "$(date '+%F %T') $n on $(hostname) ($gpu): stage 293 on Run:ai, warm.py cee2a4d38d02, ${cmd[*]:1}"
  "${cmd[@]}"; } > $D/logs/$n.log 2>&1
grep -qx DONE $D/logs/$n.log || { echo "$n did not finish: no DONE line in its log"; exit 1; }
python - "$D/runs/$n/report.json" "$BANK" "$nb" <<'EOF'
import json, sys
a = json.load(open(sys.argv[1]))["args"]
want = {"bank": sys.argv[2], "content_units": "8", "cut_residual": "True", "backbone": "ae", "code_neighbours": sys.argv[3],
        "t1key": "t1_04", "steps": "20000", "predict_weight": "0.0"}
bad = {k: (a.get(k), v) for k, v in want.items() if a.get(k) != v}
assert not bad, bad
print("report:", {k: a[k] for k in want})
EOF
echo DONE > $O/DONE_${ARM}_s$SEED
echo "$(date '+%F %T') $n DONE"

#!/bin/bash
# Does saving more often change the trained network? Made-up scans: the same run, evaluated every 100 and every 125 steps.   bash every_test.sh CHECKOUT_OF_trial_l.sh_small
cd "$1" || exit 1
D=out/burden_feasibility_20261102; A=$D/adni; SHIM=out/regional_pilot_20261028/shim:. PY=$(dirname "$1")/bin/python Z=$A/runs/every; mkdir -p $Z
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 S415_BOXES=$A/stage212/parcels212.npz PYTHONWARNINGS=ignore S418_LOOK=100000
for e in 100 125; do
  R=$Z/e$e/adni_n4_96_codebatch_predict0_aimlocal418_small256w0_c512_20k_j1p5_aeenc_scanonly_s42; mkdir -p $Z/e$e
  PYTHONPATH=$D/stage418p:$D/stage305:$D/stage90:$D:$SHIM $PY $D/stage418p/runl418.py train $D/adni/stage418p/targets_local.npz $A/bank_n4_96 $R cold 500 $e --pool tail --t1key t1 --real --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 \
    --content-units 512 --code-batches 50 --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual --seed 42 --jitter 1.5 > $Z/$e.log 2>&1; tail -n 1 $Z/$e.log
done
$PY - $Z <<'P'
import sys, torch
from pathlib import Path
a, b = (torch.load(next(Path(sys.argv[1]).glob(f"e{e}/*/model_00500.pt")), map_location="cpu") for e in (100, 125))
print("largest gap of the weights:", {q: max(float((a[q][k].float() - b[q][k].float()).abs().max()) for k in a[q]) for q in ("model", "small", "pool")})
P

#!/bin/bash
# the unbroken run of mock450.sh once more, to see how much two equal runs differ on this card
W=$1; HERE=$(cd "$(dirname "$0")" && pwd); D=out/burden_feasibility_20261102; cd "$W/checkout" || exit 1
export PATH=$W/bin:$PATH S450_STEPS=100 S450_EVERY=50 S450_SAVE=10 S450_REBUILD=20 S450_PAUSE=1 S450_LOOK=1 S420_EDGE=48 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
PYTHONPATH=$D/stage450:$D/stage333:$D/stage305:$D/stage90:$D:out/regional_pilot_20261028/shim:. python "$D/stage450/whole450.py" train "$D/adni/bank_n4_96" "$W/again_j1p5_" cold 100 50 --pool tail --t1key t1 --real --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 512 --keep-checkpoints --backbone ae --cut-residual --jitter 1.5 --code-batches 20 --code-neighbours 63 --batch-size 64 --projector 512 --match-head 128 --seed 42 > "$W/again.log" 2>&1
python - "$W/unbroken_j1p5_/model_00100.pt" "$W/again_j1p5_/model_00100.pt" <<'P'
import sys, torch
a, b = (torch.load(f, map_location="cpu", weights_only=False) for f in sys.argv[1:])
print("two unbroken runs, largest gap:", max(float((a[p][k].double() - b[p][k].double()).abs().max()) for p in ("model", "pool") for k in a[p] if a[p][k].numel()), "; head:", max(float((v.double() - b["projector"]["head"][k].double()).abs().max()) for k, v in a["projector"]["head"].items()))
P

#!/bin/bash
# Stage 167 on the PC (rules in HANDOFF section 6, written 9 Dec about 10:40), before any submission:
#  1. parity: stage 166's parcel_warm.py and stage 167's without --parcel-batches (with --keep-step 50, which touches
#     no training), GEO16, seed 166, 100 steps, records every 50, both deterministic on the GPU (stage 166's wrapper);
#     the loss traces and records must match exactly. Until they do, nothing is submitted.
#  2. arm B smoke: --parcel-batches, GEO16, seed 166, 200 steps, records every 100, --keep-step 100: a step's time and
#     the GPU's peak memory; the exports (trained, the step-100 checkpoint, floor, shifted).
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage167
O=$S/smoke
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
BANK=$D/bank_causal_nofield_fixedpos
GEO=$D/causal/stage151/parcels.npz
mkdir -p $O
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:. PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8
det() {  # run a script deterministically: det SCRIPT ARGS...
    $PY - "$@" <<'PYEOF'
import runpy, sys, torch
torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
torch.use_deterministic_algorithms(True)
sys.argv = sys.argv[1:]
sys.path.insert(0, __import__("os").path.dirname(sys.argv[0]))
runpy.run_path(sys.argv[0], run_name="__main__")
PYEOF
}
echo "$(date '+%F %T') parity"
rm -rf $O/parity_166 $O/parity_167
det $D/causal/stage166/parcel_warm.py $BANK $O/parity_166 cold 100 50 --seed 166 --parcels $GEO --key geometric \
    --device cuda > $O/parity_166.log 2>&1 || { echo "stage 166's parcel_warm failed"; exit 1; }
det $S/parcel_warm.py $BANK $O/parity_167 cold 100 50 --seed 166 --parcels $GEO --key geometric --keep-step 50 \
    --device cuda > $O/parity_167.log 2>&1 || { echo "stage 167's parcel_warm failed"; exit 1; }
$PY - $O/parity_166/report.json $O/parity_167/report.json <<'PYEOF' | tee $O/parity.txt
import json, sys
a, b = (json.load(open(p))["history"] for p in sys.argv[1:])
same = [len(a) == len(b)] + [x["loss"] == y["loss"] and x["test"] == y["test"] for x, y in zip(a, b)]
for x, y in zip(a, b):
    print("step", x["step"], "loss", "identical" if x["loss"] == y["loss"] else f"DIFFERS {x['loss']} vs {y['loss']}",
          "| records", "identical" if x["test"] == y["test"] else "DIFFER")
print("PARITY", "PASSES" if all(same) else "FAILS")
PYEOF
grep -q "PARITY PASSES" $O/parity.txt || { echo "$(date '+%F %T') parity fails: stop"; exit 1; }
test -f $O/parity_167/model_50.pt || { echo "--keep-step 50 wrote no model_50.pt"; exit 1; }
echo "$(date '+%F %T') device bank against the files, on the main bank's training subjects"
$PY - $BANK <<'PYEOF' | tee $O/device_bank.txt
import sys, numpy as np, torch
sys.path.insert(0, "out/burden_feasibility_20261102/causal/stage167")
import parcel_warm as P
bank = P.C.load_warm().Bank(sys.argv[1], "train", "t1_04", residual=True)
held = P.DeviceBank(bank, "cuda")
rng = np.random.default_rng(167)
same = [torch.equal(held.images(i, "cuda"), bank.images(i, "cuda"))
        for i in [rng.choice(len(bank), 32, replace=False) for _ in range(5)] + [np.arange(len(bank) - 32, len(bank))]]
print("device bank", tuple(held.views[0].shape), "per view; batches identical:", sum(same), "of", len(same))
print("DEVICE BANK", "MATCHES" if all(same) else "DIFFERS")
PYEOF
grep -q "DEVICE BANK MATCHES" $O/device_bank.txt || { echo "$(date '+%F %T') the device bank differs: stop"; exit 1; }
echo "$(date '+%F %T') arm B smoke"
rm -rf $O/b_s166
( while sleep 5; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; done ) > $O/gpu_mem.txt &
MON=$!
$PY $S/parcel_warm.py $BANK $O/b_s166 cold 200 100 --seed 166 --parcels $GEO --key geometric --parcel-batches \
    --keep-step 100 --device cuda > $O/b_s166.log 2>&1
rc=$?
kill $MON
echo "arm B smoke exit $rc, peak GPU memory $(sort -n $O/gpu_mem.txt | tail -1) MiB, $(grep -o '[0-9.]*s/step' $O/b_s166.log | tail -1)"
[ $rc -eq 0 ] || exit 1
for args in "" "--checkpoint model_100.pt" "--untrained" "--shift-tag 2"; do
    tag=$(echo "$args" | tr -d ' -' | sed 's/checkpointmodel_\([0-9]*\).pt/at\1/')
    $PY $S/parcel_warm.py export $O/b_s166 $O/b_s166_${tag:-trained}.npz $args --device cuda 2>&1 | tail -1 || exit 1
done
echo "$(date '+%F %T') SMOKE DONE"

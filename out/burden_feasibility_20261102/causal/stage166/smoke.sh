#!/bin/bash
# Stage 166 on the PC (rules in HANDOFF section 6, written 8 Dec 19:10): the parity check, then the GEO16 smoke run.
#  1. parity: crop_warm.py and parcel_warm.py --parcels stage145, seed 81, 200 steps, both deterministic on the GPU
#     (a wrapper sets cudnn.deterministic and use_deterministic_algorithms; neither script changes); the loss traces
#     and records must match exactly. Until they do, nothing is submitted.
#  2. GEO16 smoke: 200 steps at seed 166, timing a step and the GPU's peak memory; exports (trained, floor, shifted).
#  3. the --real path on the synthetic bank read as a real one (no latents): 100 steps and a real export.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage166
O=$S/smoke
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
BANK=$D/bank_causal_nofield_fixedpos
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
rm -rf $O/parity_crop $O/parity_parcel
det $D/causal/stage145/crop_warm.py $BANK $O/parity_crop cold 200 100 --seed 81 --device cuda > $O/parity_crop.log 2>&1 || { echo "crop_warm failed"; exit 1; }
det $S/parcel_warm.py $BANK $O/parity_parcel cold 200 100 --seed 81 --parcels stage145 --device cuda > $O/parity_parcel.log 2>&1 || { echo "parcel_warm failed"; exit 1; }
$PY - $O/parity_crop/report.json $O/parity_parcel/report.json <<'PYEOF' | tee $O/parity.txt
import json, sys
a, b = (json.load(open(p))["history"] for p in sys.argv[1:])
same = [len(a) == len(b)] + [x["loss"] == y["loss"] and x["test"] == y["test"] for x, y in zip(a, b)]
for x, y in zip(a, b):
    print("step", x["step"], "loss", "identical" if x["loss"] == y["loss"] else f"DIFFERS {x['loss']} vs {y['loss']}",
          "| records", "identical" if x["test"] == y["test"] else "DIFFER")
print("PARITY", "PASSES" if all(same) else "FAILS")
PYEOF
grep -q "PARITY PASSES" $O/parity.txt || { echo "$(date '+%F %T') parity fails: stop"; exit 1; }
echo "$(date '+%F %T') GEO16 smoke"
rm -rf $O/geo16_s166
( while sleep 5; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; done ) > $O/gpu_mem.txt &
MON=$!
$PY $S/parcel_warm.py $BANK $O/geo16_s166 cold 200 100 --seed 166 --parcels $D/causal/stage151/parcels.npz --key geometric --device cuda > $O/geo16_s166.log 2>&1
rc=$?
kill $MON
echo "GEO16 smoke exit $rc, peak GPU memory $(sort -n $O/gpu_mem.txt | tail -1) MiB"
[ $rc -eq 0 ] || exit 1
for args in "" "--untrained" "--shift-tag 2"; do
    tag=$(echo "$args" | tr -d ' -')
    $PY $S/parcel_warm.py export $O/geo16_s166 $O/geo16_s166_${tag:-trained}.npz $args --device cuda 2>&1 | tail -1 || exit 1
done
echo "$(date '+%F %T') real path"
rm -rf $O/real_s166
$PY $S/parcel_warm.py $BANK $O/real_s166 cold 100 50 --seed 166 --parcels $D/causal/stage151/parcels.npz --key geometric --real --jitter 3 --rotate 3 --group 8 --test-subjects 300 --device cuda > $O/real_s166.log 2>&1 || { echo "real run failed"; exit 1; }
$PY $S/parcel_warm.py export $O/real_s166 $O/real_s166_blocks.npz --device cuda 2>&1 | tail -1 || exit 1
echo "$(date '+%F %T') SMOKE DONE"

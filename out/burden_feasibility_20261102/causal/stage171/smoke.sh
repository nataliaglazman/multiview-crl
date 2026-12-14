#!/bin/bash
# Stage 171 on the PC (rules in HANDOFF section 6, written 9 Dec 23:06), before any submission:
#  1. parity: stage 171's copy without --untied against stage 167's deterministic runs from stage 169's smoke
#     (GEO16, seed 166, 100 steps, records every 50; arms A and B): losses and records identical;
#  2. one start: with --untied (arm A's batches, deterministic, 100 steps), the step-0 record equals stage 167's;
#  3. smoke: --untied, 200 steps, records every 100, --keep-step 100, its four exports; speed and peak memory.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
BANK=$D/bank_causal_nofield_fixedpos
GEO=$D/causal/stage151/parcels.npz
REF=$D/causal/stage169/smoke
S=$D/causal/stage171
O=$S/smoke
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:. PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8
det() {
    $PY - "$@" <<'PYEOF'
import runpy, sys, torch
torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
torch.use_deterministic_algorithms(True)
sys.argv = sys.argv[1:]
sys.path.insert(0, __import__("os").path.dirname(sys.argv[0]))
runpy.run_path(sys.argv[0], run_name="__main__")
PYEOF
}
mkdir -p $O
for mode in a b untied; do
    flag=""; [ $mode = b ] && flag="--parcel-batches"; [ $mode = untied ] && flag="--untied"
    echo "$(date '+%F %T') parity $mode"
    rm -rf $O/parity_$mode
    det $S/parcel_warm.py $BANK $O/parity_$mode cold 100 50 --seed 166 --parcels $GEO --key geometric $flag \
        --device cuda > $O/parity_$mode.log 2>&1 || { echo "parity $mode failed"; exit 1; }
done
$PY - $O $REF <<'PYEOF' | tee $O/parity.txt
import json, sys
o, ref = sys.argv[1:]
ok = True
for mode in "ab":
    r = json.load(open(f"{ref}/parity_{mode}_167/report.json"))["history"]
    h = json.load(open(f"{o}/parity_{mode}/report.json"))["history"]
    same = len(h) == len(r) and all(x["loss"] == y["loss"] and x["test"] == y["test"] for x, y in zip(r, h))
    ok &= same
    print(f"arm {mode.upper()} without --untied against stage 167:", "identical" if same else "DIFFERS")
r = json.load(open(f"{ref}/parity_a_167/report.json"))["history"]
u = json.load(open(f"{o}/parity_untied/report.json"))["history"]
start = u[0]["test"] == r[0]["test"]
ok &= start
print("--untied step-0 record against stage 167's:", "identical" if start else "DIFFERS")
for x, y in zip(r[1:], u[1:]):
    print(f"  step {x['step']}: mean loss shared {x['loss'].get('mean', float('nan')):.3f}, untied "
          f"{y['loss'].get('mean', float('nan')):.3f} (described)")
print("PARITY", "PASSES" if ok else "FAILS")
PYEOF
grep -q "PARITY PASSES" $O/parity.txt || { echo "$(date '+%F %T') parity fails: stop"; exit 1; }
echo "$(date '+%F %T') smoke untied"
rm -rf $O/untied_s166
( while sleep 5; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; done ) > $O/untied_gpu.txt &
MON=$!
$PY $S/parcel_warm.py $BANK $O/untied_s166 cold 200 100 --seed 166 --parcels $GEO --key geometric --untied \
    --keep-step 100 --device cuda > $O/untied_s166.log 2>&1
rc=$?
kill $MON
echo "stage 171 untied_s166 exit $rc, peak GPU memory $(sort -n $O/untied_gpu.txt | tail -1) MiB," \
     "$(grep -o '[0-9.]*s/step' $O/untied_s166.log | tail -1)" | tee -a $O/smoke_summary.txt
[ $rc -eq 0 ] || exit 1
for args in "" "--checkpoint model_100.pt" "--untrained" "--shift-tag 2"; do
    tag=$(echo "$args" | tr -d ' -' | sed 's/checkpointmodel_\([0-9]*\).pt/at\1/')
    $PY $S/parcel_warm.py export $O/untied_s166 $O/untied_s166_${tag:-trained}.npz $args --device cuda 2>&1 \
        | tail -1 | tee -a $O/smoke_summary.txt || exit 1
done
echo "$(date '+%F %T') SMOKE DONE"

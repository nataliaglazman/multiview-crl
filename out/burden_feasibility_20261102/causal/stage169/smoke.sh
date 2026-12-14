#!/bin/bash
# Stages 169 and 170 on the PC (rules in HANDOFF section 6, written 9 Dec 22:43), before any submission:
#  1. parity: stage 167's parcel_warm.py against stage 169's and stage 170's copies without their new flags, GEO16,
#     seed 166, 100 steps, records every 50, deterministic on the GPU; with and without --parcel-batches. Loss traces
#     and records must match exactly. Until they do, nothing is submitted.
#  2. smokes, 200 steps, records every 100, --keep-step 100: 169 with --readout dense, 170 with --gates (cost .05,
#     a smoke value only; the run's cost comes from the calibration), each with its four exports; speed and peak memory.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
BANK=$D/bank_causal_nofield_fixedpos
GEO=$D/causal/stage151/parcels.npz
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
O=$D/causal/stage169/smoke
mkdir -p $O $D/causal/stage170/smoke
for mode in a b; do
    flag=""; [ $mode = b ] && flag="--parcel-batches"
    for st in 167 169 170; do
        echo "$(date '+%F %T') parity $mode stage $st"
        rm -rf $O/parity_${mode}_$st
        det $D/causal/stage$st/parcel_warm.py $BANK $O/parity_${mode}_$st cold 100 50 --seed 166 --parcels $GEO \
            --key geometric $flag --device cuda > $O/parity_${mode}_$st.log 2>&1 || { echo "stage $st $mode failed"; exit 1; }
    done
done
$PY - $O <<'PYEOF' | tee $O/parity.txt
import json, sys
o = sys.argv[1]
ok = True
for mode in "ab":
    ref = json.load(open(f"{o}/parity_{mode}_167/report.json"))["history"]
    for st in ("169", "170"):
        h = json.load(open(f"{o}/parity_{mode}_{st}/report.json"))["history"]
        same = len(h) == len(ref) and all(x["loss"] == y["loss"] and x["test"] == y["test"] for x, y in zip(ref, h))
        ok &= same
        print(f"arm {mode.upper()}: stage {st} against stage 167, steps {[x['step'] for x in h]}:",
              "identical" if same else "DIFFERS")
print("PARITY", "PASSES" if ok else "FAILS")
PYEOF
grep -q "PARITY PASSES" $O/parity.txt || { echo "$(date '+%F %T') parity fails: stop"; exit 1; }
smoke() {  # smoke STAGE NAME ARGS...
    local st=$1 name=$2; shift 2
    local S=$D/causal/stage$st/smoke
    echo "$(date '+%F %T') smoke $st $name"
    rm -rf $S/$name
    ( while sleep 5; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; done ) > $S/${name}_gpu.txt &
    local MON=$!
    $PY $D/causal/stage$st/parcel_warm.py $BANK $S/$name cold 200 100 --seed 166 --parcels $GEO --key geometric \
        --keep-step 100 --device cuda "$@" > $S/$name.log 2>&1
    local rc=$?
    kill $MON
    echo "stage $st $name exit $rc, peak GPU memory $(sort -n $S/${name}_gpu.txt | tail -1) MiB," \
         "$(grep -o '[0-9.]*s/step' $S/$name.log | tail -1)" | tee -a $S/smoke_summary.txt
    [ $rc -eq 0 ] || return 1
    for args in "" "--checkpoint model_100.pt" "--untrained" "--shift-tag 2"; do
        tag=$(echo "$args" | tr -d ' -' | sed 's/checkpointmodel_\([0-9]*\).pt/at\1/')
        $PY $D/causal/stage$st/parcel_warm.py export $S/$name $S/${name}_${tag:-trained}.npz $args --device cuda 2>&1 \
            | tail -1 | tee -a $S/smoke_summary.txt || return 1
    done
}
smoke 169 dense_s166 --readout dense || exit 1
smoke 170 gates_s166 --gates --gate-cost 0.05 || exit 1
echo "$(date '+%F %T') SMOKE DONE"

#!/bin/bash
# Stage 179's ADNI smoke inside one Run:ai A100 (rules in causal/stage179/NOTES.md, written 10 Dec 20:38, amended
# 11 Dec 08:03; copied to out/burden_feasibility_20261102/stage179/ on the cluster): seed 42, 200 steps, records every
# 100, the step-100 model kept, --real --parcel-batches --readout dense on stage 131's 2 mm bank and stage 156's GEO16;
# then one trained export. Prints the speed, the peak GPU memory (torch's, and nvidia-smi's every 5 s) and the export's
# shapes. The run folder and the export (per-subject blocks) stay on the cluster.
#   bash out/burden_feasibility_20261102/stage179/job_smoke.sh
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage179/smoke
mkdir -p "$O"
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:. PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
echo "$(date '+%F %T') stage 179 smoke on $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
( while sleep 5; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; done ) > "$O/gpu_mem.txt" 2> /dev/null &
MON=$!
rm -rf "$O/run_s42"
python - "$D/stage179/parcel_warm.py" "$A/bank_n4_96" "$O/run_s42" cold 200 100 --seed 42 \
    --parcels "$A/stage156/work/parcels.npz" --key GEO16 --real --t1key t1 --jitter 3 --rotate 3 --parcel-batches \
    --readout dense --keep-step 100 --device cuda <<'EOF'
import os, runpy, sys, torch
sys.argv = sys.argv[1:]
sys.path.insert(0, os.path.dirname(sys.argv[0]))
try:
    runpy.run_path(sys.argv[0], run_name="__main__")
except SystemExit as e:
    if e.code not in (None, 0):
        raise
finally:
    print(f"PEAK torch allocated {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB, "
          f"reserved {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB", flush=True)
EOF
rc=$?
kill $MON
echo "smoke exit $rc; peak nvidia-smi $(sort -n "$O/gpu_mem.txt" | tail -1) MiB"
[ $rc -eq 0 ] || exit 1
python "$D/stage179/parcel_warm.py" export "$O/run_s42" "$O/export_s42.npz" --device cuda 2>&1 | tail -1 | cut -c1-240
echo "$(date '+%F %T') SMOKE DONE"

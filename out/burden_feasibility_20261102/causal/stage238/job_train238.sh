#!/bin/bash
# Stage 238, one seed inside one Run:ai GPU job (rules in causal/stage238/NOTES.md): box_infonce_cb.py trains stage 213's
# per-box InfoNCE code with code batches (each box's batches rebuilt every 500 steps from its current code: an anchor and
# its 63 nearest training subjects) on the 2 mm bank's training split over stage 212's 256 boxes, then exports every bank
# subject's codes, trained and untrained, into adni/stage238/exports/ (they stay on the cluster). A finished run is left
# alone; an unfinished one (a preempted pod's retry) is moved aside and trained again from step 0. The job always exits
# 0, so Run:ai never reruns a crash; its last line says DONE or FAILED.
#   bash out/burden_feasibility_20261102/stage238/job_train238.sh SEED
set -uo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage238
seed=$1
RUN=$O/runs/s$seed
fail() { echo "$(date '+%F %T') stage 238 s$seed FAILED: $1"; exit 0; }
mkdir -p "$O/runs" "$O/exports" || fail "cannot make $O"
export PYTHONPATH=. PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8  # the repo's data/cluster_batches.py
echo "$(date '+%F %T') stage 238 s$seed on $(hostname): $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1)"
python -c "import torch, data.cluster_batches as cb; assert torch.cuda.is_available()
assert cb.__file__.endswith('/data/cluster_batches.py'), cb.__file__
print('torch', torch.__version__, 'cuda', torch.version.cuda)" || fail "no GPU, or the repo's data.cluster_batches is missing"
if [ -d "$RUN" ] && [ ! -e "$RUN/DONE" ]; then
    mv "$RUN" "$O/runs/s${seed}_partial_$(date +%Y%m%d%H%M%S)" || fail "cannot move the unfinished run aside"
    echo "an unfinished run was moved aside; training again from step 0"
fi
if [ ! -e "$RUN/DONE" ]; then
    python "$D/stage238/box_infonce_cb.py" train "$A/bank_n4_96" "$A/stage212/parcels212.npz" "$RUN" --seed "$seed" \
        --code-batches 500 --code-neighbours 63 --device cuda || fail "training exited with status $?"
fi
for kind in trained untrained; do
    out=$O/exports/s${seed}_$kind.npz
    [ -s "$out" ] && continue
    args=()
    [ "$kind" = untrained ] && args=(--untrained)
    python "$D/stage238/box_infonce_cb.py" export "$RUN" "$out.part.npz" "${args[@]}" --device cuda \
        || fail "the $kind export exited with status $?"
    mv "$out.part.npz" "$out" || fail "cannot move the $kind export into place"
done
echo "$(date '+%F %T') stage 238 s$seed DONE"
exit 0

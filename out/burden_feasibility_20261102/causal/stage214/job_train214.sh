#!/bin/bash
# Stage 214, one seed inside one Run:ai GPU job (rules in causal/stage214/NOTES.md): box_t1t1.py trains the per-box
# T1-T1 InfoNCE code (stage 213's, each box's T1 paired with a second augmented copy of itself) on the 2 mm bank's
# training split over stage 212's 256 boxes, then exports every bank subject's T1 codes, trained and untrained, into
# adni/stage214/exports/ (they stay on the cluster). A finished run is left alone; an
# unfinished one (a preempted pod's retry) is moved aside and trained again from step 0. The job always exits 0, so
# Run:ai never reruns a crash; its last line says DONE or FAILED.
#   bash out/burden_feasibility_20261102/stage214/job_train214.sh SEED
set -uo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage214
seed=$1
RUN=$O/runs/s$seed
fail() { echo "$(date '+%F %T') stage 214 s$seed FAILED: $1"; exit 0; }
mkdir -p "$O/runs" "$O/exports" || fail "cannot make $O"
export PYTHONPATH=$D/stage214:$D/stage213 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
echo "$(date '+%F %T') stage 214 s$seed on $(hostname): $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1)"
python -c "import torch; assert torch.cuda.is_available(); print('torch', torch.__version__, 'cuda', torch.version.cuda)" \
    || fail "no GPU"
if [ -d "$RUN" ] && [ ! -e "$RUN/DONE" ]; then
    mv "$RUN" "$O/runs/s${seed}_partial_$(date +%Y%m%d%H%M%S)" || fail "cannot move the unfinished run aside"
    echo "an unfinished run was moved aside; training again from step 0"
fi
if [ ! -e "$RUN/DONE" ]; then
    python "$D/stage214/box_t1t1.py" train "$A/bank_n4_96" "$A/stage212/parcels212.npz" "$RUN" --seed "$seed" \
        --device cuda || fail "training exited with status $?"
fi
for kind in trained untrained; do
    out=$O/exports/s${seed}_$kind.npz
    [ -s "$out" ] && continue
    args=()
    [ "$kind" = untrained ] && args=(--untrained)
    python "$D/stage214/box_t1t1.py" export "$RUN" "$out.part.npz" "${args[@]}" --device cuda \
        || fail "the $kind export exited with status $?"
    mv "$out.part.npz" "$out" || fail "cannot move the $kind export into place"
done
echo "$(date '+%F %T') stage 214 s$seed DONE"
exit 0

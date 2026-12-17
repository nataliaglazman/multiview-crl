#!/bin/bash
# Stage 218, one seed inside one Run:ai GPU job (rules in causal/stage218/NOTES.md): stage 215's box_continue.py
# continues stage 216's run of this seed from its step-80,000 network to step 160,000 (every setting stage 213's; the
# draws replayed; Adam and the loss scaler restarted), then stage 213's box_infonce.py exports every bank subject's codes
# into adni/stage218/exports/ (they stay on the cluster). Stage 216's run is only read. A finished run is left alone; an
# unfinished one (a preempted pod's retry) is moved aside and continued again from step 80,000. The job always exits
# 0, so Run:ai never reruns a crash; its last line says DONE or FAILED.
#   bash out/burden_feasibility_20261102/stage218/job_train218.sh SEED
set -uo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage218
seed=$1
SRC=$A/stage216/runs/s$seed
RUN=$O/runs/s$seed
fail() { echo "$(date '+%F %T') stage 218 s$seed FAILED: $1"; exit 0; }
mkdir -p "$O/runs" "$O/exports" || fail "cannot make $O"
export PYTHONPATH=$D/stage215:$D/stage213 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
echo "$(date '+%F %T') stage 218 s$seed on $(hostname): $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1)"
python -c "import torch; assert torch.cuda.is_available(); print('torch', torch.__version__, 'cuda', torch.version.cuda)" \
    || fail "no GPU"
[ -e "$SRC/DONE" ] && [ -s "$SRC/model.pt" ] || fail "stage 216's run s$seed is not finished"
if [ -d "$RUN" ] && [ ! -e "$RUN/DONE" ]; then
    mv "$RUN" "$O/runs/s${seed}_partial_$(date +%Y%m%d%H%M%S)" || fail "cannot move the unfinished run aside"
    echo "an unfinished run was moved aside; continuing again from step 80,000"
fi
if [ ! -e "$RUN/DONE" ]; then
    python "$D/stage215/box_continue.py" "$SRC" "$RUN" --steps 160000 --device cuda || fail "training exited with status $?"
fi
out=$O/exports/s${seed}_160k.npz
if [ ! -s "$out" ]; then
    python "$D/stage213/box_infonce.py" export "$RUN" "$out.part.npz" --device cuda || fail "the export exited with status $?"
    mv "$out.part.npz" "$out" || fail "cannot move the export into place"
fi
echo "$(date '+%F %T') stage 218 s$seed DONE"
exit 0

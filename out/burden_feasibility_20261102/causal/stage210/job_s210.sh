#!/bin/bash
# Stage 210 on CREATE (rules in causal/stage210/NOTES.md, written 14 Dec about 14:40, before any run): stage 157 step
# 3's 1 mm recipe with --content-units 64, one seed, run by warm157.py (the cluster's tracked warm.py plus --resume),
# then exported with stage90/adni_width.py as stage 157's were. Stage 157's job_s157c.sh without the smoke branch.
#   job_s210.sh SEED    20,000 steps. Safe to rerun: a link continues from the last evaluation's resume.pt, or exports
#                       a finished run; every log is appended to.
# Only the logs and the GPU samples are meant to leave CREATE (after the subject-ID check); the export goes to Run:ai.
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage210
SEED=$1
RECIPE=(--pool tail --t1key t1 --real --residual --jitter 6 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce
    --predict-weight 1 --code-batches 500 --code-neighbours 31 --content-units 64 --resume)
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
mkdir -p "$O/logs" "$O/exports" "$A/runs" "$A/logs"
echo "$(date '+%F %T') stage 210 seed $SEED on $(hostname)"
python -c "import torch; p = torch.cuda.get_device_properties(0); print(p.name, round(p.total_memory / 2**30, 1), 'GiB')"

name=adni_n4_192_codebatch_predict1_c64_20k_j6_s$SEED
log=$A/logs/$name.log
finished() { grep -q '^DONE' "$log" 2> /dev/null; }
if finished; then
    echo "$name already finished"
else
    sampler=
    if command -v nvidia-smi > /dev/null; then
        nvidia-smi --query-gpu=timestamp,memory.used,memory.total --format=csv,noheader,nounits -l 30 \
            >> "$O/logs/gpu_s$SEED.csv" 2> /dev/null &
        sampler=$!
    fi
    where=start
    [ -f "$A/runs/$name/resume.pt" ] && where=resume
    echo "$(date '+%F %T') $name: $where; warm157.py $A/bank_n4_192 cold 20000 2000 ${RECIPE[*]} --seed $SEED" >> "$log"
    python "$D/warm157.py" "$A/bank_n4_192" "$A/runs/$name" cold 20000 2000 "${RECIPE[@]}" --seed "$SEED" \
        >> "$log" 2>&1 || true
    [ -n "$sampler" ] && kill "$sampler" 2> /dev/null || true
fi
finished || { echo "$name did not finish: $(tail -2 "$log")"; touch "$O/FAILED_s$SEED"; exit 1; }
rm -f "$O/FAILED_s$SEED"
echo "$(date '+%F %T') trained"
if [ ! -f "$O/EXPORTED_s$SEED" ]; then
    python "$D/stage90/adni_width.py" export "$O/exports" "$A/runs/$name" >> "$O/logs/export_s$SEED.log" 2>&1 \
        || { echo "export failed: $(tail -3 "$O/logs/export_s$SEED.log")"; touch "$O/FAILED_s$SEED"; exit 1; }
    grep '^EXPORT\|^reuse' "$O/logs/export_s$SEED.log" | tail -1
    touch "$O/EXPORTED_s$SEED"
fi
cp "$log" "$O/logs/run_s$SEED.log"
if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$O/logs/run_s$SEED.log"; then echo "the run's log holds a subject ID"; exit 1; fi
echo "$(date '+%F %T') stage 210 seed $SEED DONE"

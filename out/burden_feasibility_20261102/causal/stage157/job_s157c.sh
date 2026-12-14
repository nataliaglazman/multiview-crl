#!/bin/bash
# Stage 157 step 3 inside one Run:ai A100 job (rules in HANDOFF section 6, written 8 Dec about 09:35, before any
# result): stage 131's recipe on the 1 mm bank adni/bank_n4_192 with --jitter 6, run by warm157.py (the cluster's
# tracked warm.py plus --resume), then exported with stage90/adni_width.py as stage 131's were.
#   job_s157c.sh SEED    one seed, 20,000 steps. Safe to restart: Run:ai reruns a preempted pod from the top, and the
#                        run continues from its last evaluation's resume.pt; every log is appended to.
#   job_s157c.sh smoke   the smoke run: 200 steps of seed 42, stopped at 100 and resumed (so the resume is exercised
#                        at 1 mm on the GPU), GPU memory sampled every 5 s, then exported. Writes smoke.json.
# Only the logs, smoke.json and the GPU samples are meant to leave the cluster; runs and exports stay.
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage157
SEED=$1
RECIPE=(--pool tail --t1key t1 --real --residual --jitter 6 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce
    --predict-weight 1 --code-batches 500 --code-neighbours 31 --content-units 20 --resume)
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
mkdir -p "$O/logs" "$O/exports" "$A/runs" "$A/logs"
echo "$(date '+%F %T') stage 157 step 3 ($SEED) on $(hostname)"
python -c "import torch; p = torch.cuda.get_device_properties(0); print(p.name, round(p.total_memory / 2**30, 1), 'GiB')"

if [ "$SEED" = smoke ]; then
    name=adni_n4_192_codebatch_predict1_c20_smoke
    rm -rf "${A:?}/runs/$name" "$O/smoke_export"
    : > "$O/logs/smoke_gpu.csv"
    sampler=
    if command -v nvidia-smi > /dev/null; then
        nvidia-smi --query-gpu=timestamp,memory.used,memory.total --format=csv,noheader,nounits -l 5 \
            >> "$O/logs/smoke_gpu.csv" 2> /dev/null &
        sampler=$!
    fi
    for part in 1 2; do
        stop=(--stop-at 100)
        [ "$part" = 2 ] && stop=()
        echo "$(date '+%F %T') smoke part $part"
        python "$D/stage157/smoke.py" "$O/smoke_part$part.json" -- "$A/bank_n4_192" "$A/runs/$name" cold 200 100 \
            "${RECIPE[@]}" "${stop[@]}" --seed 42 >> "$A/logs/$name.log" 2>&1 \
            || { echo "smoke part $part failed: $(tail -3 "$A/logs/$name.log")"; [ -n "$sampler" ] && kill "$sampler"; exit 1; }
    done
    [ -n "$sampler" ] && kill "$sampler"
    echo "$(date '+%F %T') smoke export"
    t0=$(date +%s)
    python "$D/stage90/adni_width.py" export "$O/smoke_export" "$A/runs/$name" > "$O/logs/smoke_export.log" 2>&1 \
        || { echo "smoke export failed: $(tail -3 "$O/logs/smoke_export.log")"; exit 1; }
    export_s=$(( $(date +%s) - t0 ))
    python "$D/stage157/smoke_read.py" "$O/smoke.json" --log "$A/logs/$name.log" --parts "$O/smoke_part1.json" \
        "$O/smoke_part2.json" --gpu "$O/logs/smoke_gpu.csv" --export-seconds "$export_s" \
        --resume-bytes "$(stat -c %s "$A/runs/$name/resume.pt")"
    cp "$A/logs/$name.log" "$O/logs/smoke_run.log"
    for f in "$O/smoke.json" "$O/logs/smoke_run.log" "$O/logs/smoke_export.log"; do
        if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then echo "$f holds a subject ID"; exit 1; fi
    done
    echo "$(date '+%F %T') stage 157 smoke DONE"
    exit 0
fi

name=adni_n4_192_codebatch_predict1_c20_20k_j6_s$SEED
log=$A/logs/$name.log
finished() { grep -q '^DONE' "$log" 2> /dev/null; }
if finished; then
    echo "$name already finished"
else
    where=start
    [ -f "$A/runs/$name/resume.pt" ] && where=resume
    echo "$(date '+%F %T') $name: $where; warm157.py $A/bank_n4_192 cold 20000 2000 ${RECIPE[*]} --seed $SEED" >> "$log"
    python "$D/warm157.py" "$A/bank_n4_192" "$A/runs/$name" cold 20000 2000 "${RECIPE[@]}" --seed "$SEED" \
        >> "$log" 2>&1 || true
fi
finished || { echo "$name did not finish: $(tail -2 "$log")"; touch "$O/FAILED_s$SEED"; exit 1; }
echo "$(date '+%F %T') trained"
python "$D/stage90/adni_width.py" export "$O/exports" "$A/runs/$name" >> "$O/logs/export_s$SEED.log" 2>&1 \
    || { echo "export failed: $(tail -3 "$O/logs/export_s$SEED.log")"; touch "$O/FAILED_s$SEED"; exit 1; }
grep '^EXPORT\|^reuse' "$O/logs/export_s$SEED.log" | tail -1
touch "$O/EXPORTED_s$SEED"
cp "$log" "$O/logs/run_s$SEED.log"
if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$O/logs/run_s$SEED.log"; then echo "the run's log holds a subject ID"; exit 1; fi
echo "$(date '+%F %T') stage 157 step 3 seed $SEED DONE"

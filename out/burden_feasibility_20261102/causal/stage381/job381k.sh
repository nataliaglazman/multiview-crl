#!/bin/bash
# Stage 381: one CPU job, saved codes only (NOTES.md). Always exits 0.
cd "$(dirname "$0")/../../.." || exit 0
export D=out/burden_feasibility_20261102; export A=$D/adni H=$D/stage381
export PYTHONPATH=$H:$D/stage380:$D/stage371:$D/stage344:$D/stage339:$D/stage328:$D/stage331:$D/stage323:$D/stage318:$D/stage305:$D/stage304/quick:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D:out/regional_pilot_20261028/shim:.:$A/stage115/vendor
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1 MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000
FLAGS="--adni $A --bank2 $A/bank_n4_96 --anchors $A/stage105/anchors.csv --freesurfer $A/stage138/freesurfer.csv --manifest $A/bank_n4_64/manifest.csv --demographics $A/stage112b/demographics.csv --apoe $A/stage112b/apoe.csv --plasma $A/stage115/upenn_plasma.csv --mmse $A/stage115/mmse.csv --tables146 $A/stage146/tables --tables173 $A/stage173/tables --ashs $A/stage208/tables/ADNI_PICSLASHS_14Dec2026.csv"
mkdir -p $A/stage381; echo "$(date "+%F %T") START stage 381 on $(hostname)"
python $H/auto381.py $A/stage381/parts_auto ${1:-1} $A/stage381/auto_${1:-1}.json $FLAGS && echo "$(date "+%F %T") JOB DONE" || echo "$(date "+%F %T") JOB FAILED"
exit 0

#!/bin/bash
# The training job itself, its cut and start check included, start to end, on made-up scans in a folder laid out like the cluster's; CPU only, 4 steps.   bash trial_jobs.sh WORK
set -uo pipefail
P=$(cd "$(dirname "$0")" && pwd) W=$(realpath "$1") ROOT=/home/ng24/projects/multiview-crl D=out/burden_feasibility_20261102 PY=/home/ng24/miniconda3/envs/monai_env/bin/python
C=$ROOT/$D/causal M=$W/checkout; R=$M/$D; rm -rf "$M"; mkdir -p "$R/adni/stage330/boxes" "$M/out" "$W/bin"
for x in training models data eval utils; do ln -s "$ROOT/$x" "$M/$x"; done
ln -s "$ROOT/out/regional_pilot_20261028" "$M/out/"; cp "$ROOT/$D"/*.py "$R/"; ln -s "$ROOT/$D/reference" "$R/reference"; ln -s "$C/stage371/cluster_code/stage90" "$R/stage90"
for s in 301 330; do mkdir -p "$R/stage$s"; cp "$C/stage$s"/*.{py,sh,npz} "$R/stage$s/" 2> /dev/null; done
for b in bank_n4_192 bank_n4_96; do ln -s "$W/$b" "$R/adni/$b"; done
for f in "$W"/boxes330/*.npy; do ln -s "$f" "$R/adni/stage330/boxes/"; done
python3 "$P/make_jobs.py" stage393 "$R/stage393"
printf '#!/bin/bash\nexec nice -n 5 %s "$@"\n' "$PY" > "$W/bin/python"; printf '#!/bin/bash\necho "made-up GPU, 0 MiB"\n' > "$W/bin/nvidia-smi"; chmod +x "$W/bin"/*
export PATH=$W/bin:$PATH CUDA_VISIBLE_DEVICES= PILOT_STEPS=4 PILOT_EVERY=2 PILOT_REBUILD=2 PILOT_SAVE=2 PILOT_CHECK=1
J=$R/stage393/job_train.sh O=$R/adni/stage393
bash "$J" two usual:42 leftright:42 | tee "$W/job1.txt"
cmp "$O/boxes_two/RIGHT_g09_val_t1.npy" "$W/right/RIGHT_g09_val_t1.npy" && echo "ok   the job's cut is the tested one"
bash "$J" two usual:42 leftright:42 | tail -n 1       # a pod started again after the end does nothing twice
ls "$O/exports"; tail -n 3 "$O/startcheck_two/steps.txt"
echo 150 > "$O/gpu_minutes_two"; bash "$J" two usual:1 | tail -n 1 | tee "$W/job2.txt"; rm "$O/gpu_minutes_two"
echo x >> "$R/stage393/sides.py"; bash "$J" two usual:1 | tail -n 1 | tee "$W/job3.txt"
tail -n 1 "$W/job1.txt" | grep -q "JOB DONE" && grep -q "limit of 150" "$W/job2.txt" && grep -q "FAILED: stage393/sides.py is not" "$W/job3.txt" && [ "$(ls "$O/exports" | wc -l)" = 4 ] && echo "TRIAL OF THE JOBS PASSES"

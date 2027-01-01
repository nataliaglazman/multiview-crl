#!/bin/bash
# After trial477.sh "train": arms A and C again, killed at step 50 and continued; the last weights must be those of the run that was never stopped.   bash trial477_restart.sh WORK
set -uo pipefail
W=$1 D=out/burden_feasibility_20261102; cd "$W/checkout" || exit 1
export PATH=/home/ng24/miniconda3/envs/monai_env/bin:$PATH PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000 CUDA_VISIBLE_DEVICES=0
echo 600 > /proc/self/oom_score_adj; ulimit -c 0
A=$D/adni O=$D/adni/stage477 H=$D/stage477
export S477_THREADS=2 S477_BOXES_SHA=$(sha256sum $A/stage212/parcels212.npz | cut -c1-12) S477_STEPS=100 S477_EVERY=50 S477_SAVE=10 S477_REBUILD=20 S477_LOOK=50
one() {
    local j=$1 run; run=$(python "$H/run477.py" name "${j:0:1}" "${j:1:1}"); local r=$A/runs/$run
    mkdir -p "$W/whole/$j"; mv "$r" "$A/logs/$run.log" "$O/DONE_$j" "$O/seconds_$j" "$W/whole/$j/" 2> /dev/null; mv "$r".* "$W/whole/$j/" 2> /dev/null; rm -rf "$O"/exports/"$j"_* "$O"/ckpt/"$j"_* "$O/curves/$j.json"
    setsid bash "$H/job_train477.sh" "${j:0:1}" "${j:1:1}" > "$W/kill_$j.log" 2>&1 & local pid=$!
    for i in $(seq 900); do [ -e "$r/model_00050.pt" ] && break; kill -0 $pid 2> /dev/null || break; sleep .1; done
    kill -9 -- "-$pid"; wait $pid 2> /dev/null; echo "$j stopped; saves $(ls "$r/resume.pt" 2> /dev/null | wc -l), last weights there: $(ls "$r/model_00100.pt" 2> /dev/null | wc -l)"
    bash "$H/job_train477.sh" "${j:0:1}" "${j:1:1}" > "$W/again_$j.log" 2>&1; tail -n 1 "$W/again_$j.log" | cut -c1-300; grep -a "continued on" "$A/logs/$run.log" | cut -c1-120
    python - "$r" "$W/whole/$j/$run" <<'P'
import json, sys, torch
from pathlib import Path
a, b = (torch.load(Path(p) / "model_00100.pt", map_location="cpu", weights_only=False) for p in sys.argv[1:])
print("largest difference of a weight to the run that was never stopped:", max(float((a[p][k].double() - b[p][k].double()).abs().max()) for p in ("model", "pool") for k in a[p] if a[p][k].numel()))
x, y = (json.loads(Path(f"{p}.errors.json").read_text()) for p in sys.argv[1:])
print("the task's error on other people, both runs:", x == y, sorted(x))
P
}
one A1 > "$W/restart_A1.txt" 2>&1 & one C1 > "$W/restart_C1.txt" 2>&1 & wait; cat "$W"/restart_{A1,C1}.txt

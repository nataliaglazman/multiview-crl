#!/bin/bash
# After trial477_restart.sh: arms A and C once more, never stopped. How far do two whole runs lie apart on this card, and on the processor (30 steps) a whole and a continued one?   bash trial477_twice.sh WORK
set -uo pipefail
W=$1 D=out/burden_feasibility_20261102; cd "$W/checkout" || exit 1
export PATH=/home/ng24/miniconda3/envs/monai_env/bin:$PATH PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000 CUDA_VISIBLE_DEVICES=0
echo 600 > /proc/self/oom_score_adj; ulimit -c 0
A=$D/adni O=$D/adni/stage477 H=$D/stage477
export S477_THREADS=2 S477_BOXES_SHA=$(sha256sum $A/stage212/parcels212.npz | cut -c1-12) S477_STEPS=100 S477_EVERY=50 S477_SAVE=10 S477_REBUILD=20 S477_LOOK=50
one() {
    local j=$1 run; run=$(python "$H/run477.py" name "${j:0:1}" "${j:1:1}"); local r=$A/runs/$run
    mkdir -p "$W/continued/$j"; mv "$r" "$A/logs/$run.log" "$O/DONE_$j" "$O/seconds_$j" "$W/continued/$j/"; mv "$r".* "$W/continued/$j/"; rm -rf "$O"/exports/"$j"_* "$O"/ckpt/"$j"_* "$O/curves/$j.json"
    bash "$H/job_train477.sh" "${j:0:1}" "${j:1:1}" > "$W/twice_$j.log" 2>&1; tail -n 1 "$W/twice_$j.log" | cut -c1-200
    python - "$W/whole/$j/$run" "$r" "$W/continued/$j/$run" <<'P'
import json, sys, torch
from pathlib import Path
load = lambda p, s: torch.load(Path(p) / f"model_{s:05d}.pt", map_location="cpu", weights_only=False)
far = lambda a, b: max(float((a[p][k].double() - b[p][k].double()).abs().max()) for p in ("model", "pool") for k in a[p] if a[p][k].numel())
whole, twice, cont = sys.argv[1:]
print("largest difference of a weight at steps 50, 100: two whole runs", *(f"{far(load(whole, s), load(twice, s)):.1e}" for s in (50, 100)), "; whole and continued", *(f"{far(load(whole, s), load(cont, s)):.1e}" for s in (50, 100)))
for p in (whole, twice, cont):
    r = json.loads((Path(p) / "report.json").read_text())["history"][-1]["heldout"]
    print("  held-out loss", round(r["heldout_loss"], 5), "the task's error on others", [round(x, 5) for x in json.loads(Path(f"{p}.errors.json").read_text())["100"]])
P
}
one A1 > "$W/twice_A1.txt" 2>&1 & one C1 > "$W/twice_C1.txt" 2>&1 & wait; cat "$W"/twice_{A1,C1}.txt

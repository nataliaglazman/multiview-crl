#!/bin/bash
# Stage 345: the three job scripts on made-up scans and codes, in folders laid out like the cluster's checkout. Processor only (the PC's GPU belongs to other work), one
# training at a time, and it is stopped if less than 4 GB of memory is left.
#   setsid nohup nice -n 10 bash mock345.sh WORK ADNI_WIDTH.py > mock345.log 2>&1 < /dev/null &          (the cluster's stage90/adni_width.py)
#   ... bash mock345.sh WORK ADNI_WIDTH.py score > mock345_score.log                                       only the scoring job
# The first training is killed after a save (a pod moved by Run:ai) and started again; every job is started once more at the end, which must change nothing.
set -uo pipefail
cd "$(dirname "$0")/../../../.." || exit 1
ROOT=$PWD D=out/burden_feasibility_20261102 C=$PWD/out/burden_feasibility_20261102/causal W=$1 WIDTH=$2 PART=${3:-all}
fail() { echo "MOCK 345 FAILS: $*"; exit 1; }
[ ! -e "$W" ] || fail "$W exists"
echo 600 > /proc/self/oom_score_adj
export PATH=$HOME/miniconda3/envs/monai_env/bin:$PATH PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8

checkout() {  # FOLDER: the code where the cluster has it
    local r=$1/$D s p
    mkdir -p "$r/stage345" "$r/stage90" "$1/out/regional_pilot_20261028"
    for s in 343 340 330 317 305 301 288 281 260 251 228 222 187 90; do mkdir -p "$r/stage$s"; cp "$C/stage$s"/*.{py,sh,npz} "$r/stage$s/" 2> /dev/null; done
    cp "$C"/stage345/{spots345.py,score345.py,recount345.py,job_plant345.sh,job_train345.sh,job_score345.sh} "$r/stage345/"
    cp $D/*.py "$r/"; rm -f "$r/adni_width.py"; cp "$WIDTH" "$r/stage90/adni_width.py"; cp -r $D/reference "$r/"
    mv "$r"/{chart_check,panel_check,pool_check}.py "$r/stage90/"; git -C "$ROOT" show "62f8dd47:$D/bank.py" > "$r/bank.py"  # as on the cluster
    ln -s "$ROOT/out/regional_pilot_20261028/shim" "$1/out/regional_pilot_20261028/shim"
    for p in training models data eval utils; do ln -s "$ROOT/$p" "$1/$p"; done
}

guard() {  # PID of a process group
    while kill -0 "$1" 2> /dev/null; do
        [ "$(awk '/^MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)" -ge 4 ] || { echo "less than 4 GB of memory left: stopped"; kill -9 -- "-$1"; }
        sleep 1
    done
}

# --- the spots and the training on made-up scans
if [ "$PART" = all ]; then
M=$W/checkout A=$W/checkout/$D/adni O=$W/checkout/$D/adni/stage345
checkout "$M"
mkdir -p "$A"/{logs,stage343,stage330/boxes,bank_n4_64}
PYTHONPATH=$C/stage330 python "$C/stage330/standin330.py" "$A" 72 34 34 || fail "the made-up scans"
PYTHONPATH=$C/stage330 python - "$A" <<'EOT' || fail "the made-up cuts"
import csv, sys
from pathlib import Path
import numpy as np
import window330 as W
adni, rng = Path(sys.argv[1]), np.random.default_rng(345)
_, mask = W.region_mask(16, "g02")
box = W.box_of(mask)
with open(adni / "bank_n4_64/manifest.csv", "w") as f:
    w = csv.writer(f)
    w.writerow(["subject", "mask_ml_t1"])
    for split in ("train", "val", "test"):
        w.writerows([i, 1500 + 120 * rng.standard_normal()] for i in np.load(adni / f"bank_n4_192/{split}_ids.npy", allow_pickle=True))
        for view in ("t1", "flair"):  # stage 330's cut, for this region only
            scans = np.load(adni / f"bank_n4_192/{split}_{view}.npy", mmap_mode="r")
            np.save(W.cut_file(adni / "stage330/boxes", 16, "g02", split, view), np.where(mask[box], scans[(slice(None), *box)], scans.dtype.type(0)))
EOT
cp "$C/stage343/out/place.json" "$A/stage343/place.json"
PYTHONPATH=$C/stage343:$C/stage340:$C/stage330 python "$C/stage343/spots343.py" read "$A/stage343/read.json" --adni "$A" --place "$A/stage343/place.json" > "$W/read.log" 2>&1 || fail "$(tail -n 1 "$W/read.log")"
cd "$M" || exit 1
bash $D/stage345/job_plant345.sh | tee "$W/plant.log"
tail -n 1 "$W/plant.log" | grep -q 'JOB DONE plant$' || fail "the job of the spots"
grep PLANTED "$O/logs/plant.log"
export S345_STEPS=50 S345_EVERY=25 S345_SAVE=5 S345_REBUILD=20 S345_PAUSE=1 S345_THREADS=8
start() { setsid bash $D/stage345/job_train345.sh 42 "$1" >> "$W/train.log" 2>&1 & pid=$!; guard $pid & }
start sharp_alike
for i in $(seq 6000); do [ -n "$(ls "$A"/runs/*/model_00025.pt 2> /dev/null)" ] && break; kill -0 $pid 2> /dev/null || break; sleep .2; done
sleep 1; kill -9 -- "-$pid"; wait $pid 2> /dev/null
echo "$(date +%T) killed the first training; saves: $(ls "$A"/runs/*/resume.pt 2> /dev/null | wc -l); done marks: $(ls "$O"/DONE_sharp* 2> /dev/null | wc -l)"
start sharp_alike; wait $pid; echo "$(date +%T) sharp_alike ended"
start blurred_random; wait $pid; echo "$(date +%T) blurred_random ended"
cut -c1-300 "$W/train.log"
[ "$(grep -c 'JOB DONE seed 42' "$W/train.log")" = 2 ] || { tail -n 5 "$A"/logs/adni_n4_192_*.log "$O"/logs/export_*.log 2> /dev/null | cut -c1-400; fail "the training job"; }
grep -ah '^arm ' "$A"/logs/adni_n4_192_*.log | sort -u
echo "resume lines: $(grep -ac '^resumed at step' "$A"/logs/adni_n4_192_*.log | sed 's/.*spots4_//' | tr '\n' ' ')"
before=$(ls -lR --time-style=full-iso "$O" | sha256sum)
bash $D/stage345/job_plant345.sh | cut -c21-; bash $D/stage345/job_train345.sh 42 sharp_alike blurred_random | tail -n 1 | cut -c21-
[ "$before" = "$(ls -lR --time-style=full-iso "$O" | sha256sum)" ] && echo "another start changes nothing" || fail "another start changed something"
python - "$O" <<'EOT' || fail "the curves or exports"
import glob, json, sys
import numpy as np
o, bad = sys.argv[1], []
for c, arm, kind, flag in (("sharp_alike", "F16", "alike", "codebatch"), ("blurred_random", "B16", "random", "uniform")):
    r, codes = json.load(open(f"{o}/curves/{c}_s42.json")), []
    for k in (0, 25, 50):
        d = np.load(f"{o}/exports/adni_n4_192_{arm}_g02_spots4_{kind}_{flag}_predict0_c32_20k_j3_aeenc_scanonly_s42_step{k:05d}.npz")
        codes.append(d["code_val"])
        if json.loads(str(d["meta"]))["step"] != k or d["code_train"].shape != (2, 72, 32) or d["code_test"].shape != (2, 34, 32): bad.append((c, k))
    if np.allclose(codes[0], codes[1]) or np.allclose(codes[1], codes[2]): bad.append((c, "two saved steps have the same codes"))
    if (r["arm"], r["kind"], r["seed"], [x["step"] for x in r["curve"]]) != (arm, kind, 42, [0, 25, 50]): bad.append((c, "curve"))
    print(c, "stop", r["stop"], "held-out losses", [round(x["heldout_loss"], 3) for x in r["curve"]], "training loss", r["training_loss"])
if len(glob.glob(f"{o}/exports/*.npz")) != 6: bad.append("exports")
print("curves and exports", bad or "are right")
sys.exit(bool(bad))
EOT
fi

# --- the scoring on made-up codes
cd "$ROOT" || exit 1
M=$W/checkout2 E=$C/stage330:$C/stage317:$C/stage305:$C/stage281:$C/stage260:$C/stage222:$C/stage251:$C/stage187:$C/stage288:$C/stage90:$D:out/regional_pilot_20261028/shim:.
checkout "$M"
OMP_NUM_THREADS=2 PYTHONPATH=$C/stage345:$C/stage343:$C/stage340:$E python "$C/stage345/trial345.py" "$W/world" job || fail "the made-up codes"
mv "$W/world/helps/adni" "$M/$D/adni"
cd "$M" || exit 1
S345_JOBS=6 bash $D/stage345/job_score345.sh | tee "$W/score.log"
tail -n 1 "$W/score.log" | grep -q 'JOB DONE score$' || fail "the scoring job"
grep -E '^(All gates|THE KIND|sharp minus|VERDICT)' $D/adni/stage345/rule.txt; cat $D/adni/stage345/logs/recount.log
grep -qx 'VERDICT: 1 MM DETAIL HELPS THE MODEL KEEP THE FACTOR' $D/adni/stage345/rule.txt || fail "another verdict than the made-up codes hold"
bash $D/stage345/job_score345.sh | cut -c21-
echo "MOCK 345 PASSES"
rm -rf "$W"

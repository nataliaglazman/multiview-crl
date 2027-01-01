#!/bin/bash
# Stage 349: the whole job (job_tiny349.sh) on made-up scans and codes, in a folder laid out like the cluster's checkout. Processor only.
#   setsid nohup nice -n 10 bash mock349.sh WORK ADNI_WIDTH.py > mock349.log 2>&1 < /dev/null &          (the cluster's stage90/adni_width.py)
# 140 made-up people cannot pass gates made for 1,552, so the copies used here have wide ones; trial349.py tests the narrow ones. The job is killed after a few parts (a pod
# moved by Run:ai) and started again; a third start must change nothing.
set -uo pipefail
cd "$(dirname "$0")/../../../.." || exit 1
ROOT=$PWD D=out/burden_feasibility_20261102 C=$PWD/out/burden_feasibility_20261102/causal W=$1 WIDTH=$2
fail() { echo "MOCK 349 FAILS: $*"; exit 1; }
[ ! -e "$W" ] || fail "$W exists"
echo 600 > /proc/self/oom_score_adj
export PATH=$HOME/miniconda3/envs/monai_env/bin:$PATH PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
M=$W/checkout A=$W/checkout/$D/adni O=$W/checkout/$D/adni/stage349 r=$W/checkout/$D
sha() { sha256sum "$1" | cut -c1-12; }
parts() { ls "$O/parts" 2> /dev/null | grep -vc tmp; }

# the code where the cluster has it
mkdir -p "$r"/{stage349,stage345,stage304/quick,stage90} "$M/out/regional_pilot_20261028" "$W/tmp" "$W/world"
for s in 343 340 330 323 318 317 305 301 288 281 260 251 228 222 187 90; do mkdir -p "$r/stage$s"; cp "$C/stage$s"/*.{py,sh,npz,json} "$r/stage$s/" 2> /dev/null; done
cp "$C/stage304/quick"/*.{py,json} "$r/stage304/quick/"
cp "$C"/stage349/{tiny349.py,recount349.py,job_tiny349.sh} "$r/stage349/"; cp "$C"/stage345/{spots345.py,score345.py,job_plant345.sh} "$r/stage345/"
cp $D/*.py "$r/"; rm -f "$r/adni_width.py"; cp "$WIDTH" "$r/stage90/adni_width.py"; cp -r $D/reference "$r/"
mv "$r"/{chart_check,panel_check,pool_check}.py "$r/stage90/"; git -C "$ROOT" show "62f8dd47:$D/bank.py" > "$r/bank.py"  # as on the cluster
ln -s "$ROOT/out/regional_pilot_20261028/shim" "$M/out/regional_pilot_20261028/shim"
for p in training models data eval utils; do ln -s "$ROOT/$p" "$M/$p"; done

# made-up scans, their cuts, stage 343's reader on them, and stage 345's spots
mkdir -p "$A"/{logs,stage343,stage330/boxes,bank_n4_64}
PYTHONPATH=$C/stage330 python "$C/stage330/standin330.py" "$A" 72 34 34 || fail "the made-up scans"
PYTHONPATH=$C/stage330 python - "$A" <<'EOT' || fail "the made-up cuts"
import csv, sys
from pathlib import Path
import numpy as np
import window330 as W
adni, rng = Path(sys.argv[1]), np.random.default_rng(349)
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
bash $D/stage345/job_plant345.sh | tail -n 1 | tee "$W/plant.log"
grep -q 'JOB DONE plant$' "$W/plant.log" || fail "the job of the spots"
ln -s "$A" "$W/world/adni"
E=$r/stage349:$r/stage345:$r/stage343:$r/stage340:$r/stage330
PYTHONPATH=$E python "$C/stage349/trial349.py" "$W/world" codes || fail "the made-up codes"
touch "$A/stage345/DONE_score"

# wide gates for few people, in the copies only
sed -i 's/^LINE, TRUE, KNOWS_NOTHING, SAME = .*/LINE, TRUE, KNOWS_NOTHING, SAME = 0.02, 9, 9, 1e-9/; s/STUDIES, SEED, FOLDS = \(.*\), 1000, 349, 5/STUDIES, SEED, FOLDS = \1, 50, 349, 5/' "$r/stage349/tiny349.py"
sed -i 's/^SEEDS, STUDIES, DRAWS, LINE, FAR = .*/SEEDS, STUDIES, DRAWS, LINE, FAR = (42, 1, 2, 3, 4), 50, 1000, 0.02, 99/' "$r/stage349/recount349.py"
grep -q '= 0.02, 9, 9, 1e-9$' "$r/stage349/tiny349.py" && grep -q ', 50, 349, 5' "$r/stage349/tiny349.py" && grep -q ', 0.02, 99$' "$r/stage349/recount349.py" || fail "the wide gates"
for f in stage349/tiny349.py stage349/recount349.py adni/stage343/read.json; do sed -i "s|^check $D/$f .*|check $D/$f $(sha "$r/$f")|" "$r/stage349/job_tiny349.sh"; done

export S349_JOBS=4 TMPDIR=$W/tmp
setsid bash $D/stage349/job_tiny349.sh > "$W/job.log" 2>&1 & pid=$!
for i in $(seq 6000); do [ "$(parts)" -ge 6 ] && break; kill -0 $pid 2> /dev/null || break; sleep .2; done
kill -9 -- "-$pid"; wait $pid 2> /dev/null
echo "killed after $(parts) parts; done mark: $(ls "$O/DONE" 2> /dev/null | wc -l)"
rm -rf "$W"/tmp/stage349.*
bash $D/stage349/job_tiny349.sh | tee "$W/job2.log" | cut -c1-300
tail -n 1 "$W/job2.log" | grep -q 'JOB DONE tiny$' || fail "the job"
[ -z "$(ls "$W/tmp")" ] || fail "something stayed in the pod's /tmp"
[ "$(ls "$O"/parts/*.npz | wc -l)" = 69 ] && [ ! -e "$O/readings.npz" ] || fail "the parts"
cat "$O/logs/readings.log"; grep -A 12 '^BIAS LEFT' "$O/rule.txt"; tail -n 9 "$O/logs/recount.log"
before=$(ls -lR --time-style=full-iso "$O" | sha256sum)
bash $D/stage349/job_tiny349.sh | cut -c21-
[ "$before" = "$(ls -lR --time-style=full-iso "$O" | sha256sum)" ] || fail "a third start changed something"
# a changed file of the scans or of the code stops the job
rm "$O/DONE"; echo "# changed" >> "$r/stage340/spot340.py"
bash $D/stage349/job_tiny349.sh | tail -n 1 | tee "$W/refused.log" | cut -c21-200
grep -q 'JOB FAILED: .*spot340.py is not the checked' "$W/refused.log" || fail "a changed file is not noticed"
echo "MOCK 349 PASSES"
rm -rf "$W"

#!/bin/bash
# Stage 392: the first two job scripts themselves on made-up scans, in a folder laid out like the cluster's checkout (after stage 352's mock352.sh).   bash mock392.sh WORK ADNI_WIDTH.py STEPS gPP...
# The check job on four regions only, the training killed after a save (as when Run:ai moves a pod), started again and a third time; wrong inputs must be refused.
set -uo pipefail
cd "$(dirname "$0")/../../../.." || exit 1
ROOT=$PWD D=out/burden_feasibility_20261102 C=$PWD/out/burden_feasibility_20261102/causal PY=/home/ng24/miniconda3/envs/monai_env/bin/python W=$1 AW=$2 STEPS=$3; shift 3; n=$#
echo 600 > /proc/self/oom_score_adj
export PATH=$(dirname $PY):$PATH PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000
M=$W/checkout R=$W/checkout/$D
mkdir -p "$R"/{stage392,stage330,stage301,stage228,stage90,adni} "$M/out/regional_pilot_20261028"
cp -r "$C"/stage392/{*.py,*.sh,rules_frozen.md,trainer} "$R/stage392/"; cp "$C"/stage330/*.{py,sh,npz} "$R/stage330/"
cp "$C"/stage301/{warm.py,run_resumable.sh,resume301.py} "$R/stage301/"; cp "$C"/stage228/{warm.py,export228.py} "$R/stage228/"
cp $D/*.py "$R/"; rm -f "$R/adni_width.py"; cp "$AW" "$R/stage90/adni_width.py"; cp -r $D/reference "$R/"
ln -sfn "$ROOT/out/regional_pilot_20261028/shim" "$M/out/regional_pilot_20261028/shim"
for p in training models data eval utils; do ln -sfn "$ROOT/$p" "$M/$p"; done
A=$R/adni O=$R/adni/stage392 H=$R/stage392
[ -e "$A/stage330/DONE_cut" ] || $PY "$H/world392.py" "$A" ${COUNTS:-160 48 48} "$@" || exit 1
rm -rf "${O:?}" "$W/job.log"
list=$(printf "'%s', " "$@")
sed -i "s/^SPLITS, VIEWS, REGIONS, UNITS = .*/SPLITS, VIEWS, REGIONS, UNITS = (\"train\", \"val\", \"test\"), (\"t1\", \"flair\"), (${list}), 32/; s/^COMPONENTS, PAIRED, .*/COMPONENTS, PAIRED, AGREE, ENOUGH, SHUFFLES = 100, 32, 0.3, $n, 20/" "$H/peel392.py"
s=$(sha256sum "$H/peel392.py" | cut -c1-12) f=$(sha256sum "$A/stage330/joined/F16_s42.npz" | cut -c1-12) old=$(sha256sum "$C/stage392/peel392.py" | cut -c1-12)
sed -i "s/$old/$s/; s/8e14e1679c13/$f/; s/= 96 \]/= $((n * 6)) ]/" "$H"/job_{check,train}392.sh
bash "$H/job_train392.sh" F16 1 "$1" | tail -n 1 | cut -c21-   # refused: no check yet
SECONDS=0; bash "$H/job_check392.sh" | tail -n 1; echo "check: $SECONDS s"; grep -v "^REGION" "$O/logs/leftovers.log"
bash "$H/job_check392.sh" | tail -n 1 | cut -c21-
[ "$(cat "$O/DONE_check")" = TRAIN ] || exit 1
[ -z "${CHECK_ONLY:-}" ] || { echo "MOCK 392: check job only"; exit 0; }
export S330_STEPS=$STEPS S330_EVERY=$((STEPS / 5)) S330_SAVE=10 S330_REBUILD=50 S330_PAUSE=1
setsid bash "$H/job_train392.sh" F16 1 "$@" >> "$W/job.log" 2>&1 & pid=$!
for i in $(seq 6000); do [ "$(ls "$O"/runs/*/model_$(printf %05d $((STEPS / 5))).pt 2> /dev/null | wc -l)" = $n ] && break; kill -0 $pid 2> /dev/null || break; sleep .1; done
kill -9 -- "-$pid"; wait $pid 2> /dev/null
echo "stopped the job; saves $(ls "$O"/runs/*/resume.pt 2> /dev/null | wc -l) of $n; done marks $(ls "$O"/DONE_F16* 2> /dev/null | wc -l)"
bash "$H/job_train392.sh" F16 1 "$@" >> "$W/job.log" 2>&1
cut -c1-200 "$W/job.log" | grep -E "START|done, stop|JOB|no "; grep -ah "^input of\|gate M" "$O"/logs/adni*.log | cut -c1-230
echo "resume lines $(cat "$O"/logs/adni*.log | grep -ac '^resumed at step')"
before=$(ls -l --time-style=full-iso "$O/exports" | sha256sum); bash "$H/job_train392.sh" F16 1 "$@" | tail -n 1 | cut -c21-
[ "$before" = "$(ls -l --time-style=full-iso "$O/exports" | sha256sum)" ] && echo "a third start changes nothing"
$PY "$H/world392.py" found "$A" "$O" "$@"
# refused: the scans in place of the leftovers; the leftovers of another person
export S330_STEPS=5 S330_EVERY=5; b=$O/boxes/GEO16_$1_val_flair.npy; cp "$b" "$W/keep.npy"
for way in "cp $A/stage330/boxes/GEO16_$1_val_flair.npy $b" "$PY -c \"import numpy as np; x = np.load('$W/keep.npy'); np.save('$b', x[::-1])\""; do
    eval "$way"; rm -rf "$O"/runs/*_"$1"_* "$O/DONE_F16_$1_s1"; bash "$H/job_train392.sh" F16 1 "$1" > /dev/null 2>&1; grep -ah "REFUSED" "$O"/logs/adni*_"$1"_*.log | tail -1 | cut -c1-200
done
cp "$W/keep.npy" "$b"; echo "MOCK 392 END"

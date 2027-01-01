#!/bin/bash
# Stage 368: job_train.sh itself on made-up scans in a folder laid out like the cluster's checkout: killed with every process once both runs have a
# save, started again, started a third time; then once with a limit of 0 minutes left.   ADNI_WIDTH=... bash mock368.sh ROOT CHECKOUT
set -uo pipefail
cd "$(dirname "$0")/../../../.." || exit 1
D=out/burden_feasibility_20261102 C=$D/causal ROOT=$1 M=$2; R=$M/$D A=$R/adni O=$R/adni/stage368
rm -rf "$M"; mkdir -p "$R"/{stage368,stage330,stage276,stage228,stage90} "$A"/{stage276,stage246/extra,stage330} "$O" "$M/out/regional_pilot_20261028"
export PATH=$HOME/miniconda3/envs/monai_env/bin:$PATH ADNI= S368_STEPS=60 S368_MID=20 S368_EVERY=20 S368_REBUILD=20
cp $C/stage368/*.{py,sh} "$R/stage368/"; cp $C/stage330/{window330.py,curve330.py,maps330.npz} "$R/stage330/"; cp $C/stage276/{warm.py,recorded.env} "$R/stage276/"
cp $C/stage228/{warm.py,export228.py} "$R/stage228/"; cp "$ADNI_WIDTH/adni_width.py" "$R/stage90/"; cp $D/*.py "$R/"; rm -f "$R/adni_width.py"; cp -r $D/reference "$R/"
ln -s "$PWD/out/regional_pilot_20261028/shim" "$M/out/regional_pilot_20261028/shim"
for p in training models data eval utils; do ln -s "$PWD/$p" "$M/$p"; done
ln -s "$ROOT/bank_n4_192" "$ROOT/bank_n4_96" "$A/"; ln -s "$ROOT/extra/bank_n4_192" "$A/stage276/extra192"; ln -s "$ROOT/extra/bank_n4_96" "$A/stage246/extra/bank"
ln -s "$ROOT/keep.npy" "$A/stage276/extra_keep.npy"; ln -s "$ROOT/boxes330" "$A/stage330/boxes"
read -r x1 x2 k <<< "$(PYTHONPATH=$C/stage276:$D:out/regional_pilot_20261028/shim:. python -c "import sys, warm
print(warm.extra_digest(sys.argv[1], 't1', False)[1], warm.extra_digest(sys.argv[2], 't1', False)[1], warm.kept_rows(sys.argv[3], 40)[1])" "$ROOT/extra/bank_n4_192" "$ROOT/extra/bank_n4_96" "$ROOT/keep.npy" 2> /dev/null | tail -n 1)"
printf 'KEEP_SHA=%s\nX2_DIGEST=%s\nX1_DIGEST=%s\n' "$k" "$x2" "$x1" > "$R/stage276/recorded.env"
e=$(sha256sum "$R/stage276/recorded.env" | cut -c1-12); sed -i "s/$(sha256sum $C/stage276/recorded.env | cut -c1-12)/$e/" "$R/stage368/"job_*.sh
job() { bash "$R/stage368/$@"; }
job job_train.sh 42 g09 | tail -n 1 | cut -c21-
job job_cut.sh | tail -n 3
job job_train.sh 1 g09 | cut -c21-
setsid bash "$R/stage368/job_train.sh" 42 g02 g09 > "$M/job.log" 2>&1 & pid=$!
while [ "$(ls "$A"/runs/*/resume.pt 2> /dev/null | wc -l)" -lt 2 ]; do sleep .1; kill -0 $pid 2> /dev/null || break; done
kill -9 -- "-$pid"; wait $pid 2> /dev/null; echo "stopped with $(ls "$A"/runs/*/resume.pt | wc -l) saves, $(ls "$O"/DONE_g* 2> /dev/null | wc -l) done marks"
echo 700 > "$O/gpu_minutes"; job job_train.sh 42 g02 g09 | cut -c21-; rm "$O/gpu_minutes"
job job_train.sh 42 g02 g09 | tee -a "$M/job.log" | cut -c1-200
grep -hc "^resumed after step" "$A"/logs/*.log | tr '\n' ' '; echo "runs were continued"
b=$(ls -l --time-style=full-iso "$O/exports" | sha256sum); job job_train.sh 42 g02 g09 | tail -n 1 | cut -c21-; [ "$b" = "$(ls -l --time-style=full-iso "$O/exports" | sha256sum)" ] && echo "a third start changes nothing"
ls "$O/exports" "$O/curves"; cat "$O"/DONE_g*

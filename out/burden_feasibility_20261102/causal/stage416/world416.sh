#!/bin/bash
# Stage 416: a folder laid out like the cluster's checkout, with stage 403's made-up scans (stage 330's standin330.py; hard links, read only) and this stage's files.   bash world416.sh WORK ADNI_WIDTH.py
set -uo pipefail
cd "$(dirname "$0")/../../../.." || exit 1
ROOT=$PWD D=out/burden_feasibility_20261102 C=$PWD/out/burden_feasibility_20261102/causal W=$1 AW=$2 FROM=/data/natalia/stage403_trial/m/checkout/out/burden_feasibility_20261102/adni
M=$W/checkout R=$W/checkout/$D
mkdir -p "$R"/{stage416,stage392,stage330,stage301,stage228,stage90,adni/stage330} "$M/out/regional_pilot_20261028"
rm -rf "${R:?}/stage416"; mkdir "$R/stage416"; cp -r "$C"/stage416/{RULES.md,region416.py,det416.py,cap416.py,curve416.py,read416.py,job_train416.sh,trainer} "$R/stage416/"; cp -r "$C/stage392/trainer" "$R/stage392/"; cp "$C"/stage330/*.{py,sh,npz} "$R/stage330/"
cp "$C"/stage301/{warm.py,run_resumable.sh,resume301.py} "$R/stage301/"; cp "$C"/stage228/{warm.py,export228.py} "$R/stage228/"
cp $D/*.py "$R/"; rm -f "$R/adni_width.py"; cp "$AW" "$R/stage90/adni_width.py"; cp -r $D/reference "$R/"
ln -sfn "$ROOT/out/regional_pilot_20261028/shim" "$M/out/regional_pilot_20261028/shim"
for p in training models data eval utils; do ln -sfn "$ROOT/$p" "$M/$p"; done
[ -e "$R/adni/stage330/DONE_cut" ] || { cp -al "$FROM"/bank_n4_{192,96} "$R/adni/" && cp -al "$FROM/stage330/boxes" "$R/adni/stage330/" && cp "$FROM/stage330/DONE_cut" "$R/adni/stage330/"; }

#!/bin/bash
# Stage 426: a folder laid out like the cluster's checkout, with stage 403's made-up scans (hard links, read only) and this stage's files.   bash world426.sh WORK
set -uo pipefail
cd "$(dirname "$0")/../../../.." || exit 1
ROOT=$PWD D=out/burden_feasibility_20261102 C=$PWD/out/burden_feasibility_20261102/causal W=$1 AW=/data/natalia/stage415_trial/in/adni_width.py FROM=/data/natalia/stage403_trial/m/checkout/out/burden_feasibility_20261102/adni
M=$W/checkout R=$W/checkout/$D
mkdir -p "$R"/{stage330,stage301,stage228,stage90,adni/stage330} "$M/out/regional_pilot_20261028"
rm -rf "${R:?}/stage426"; mkdir "$R/stage426"; cp -r "$C"/stage426/{*.py,*.sh,*.npz,RULES.md,trainer} "$R/stage426/"
(cd "$R/stage426" && sha256sum RULES.md *.py *.npz trainer/*.py > files.sha256)
cp "$C"/stage330/*.{py,sh,npz} "$R/stage330/"; cp "$C"/stage301/{warm.py,run_resumable.sh,resume301.py} "$R/stage301/"; cp "$C"/stage228/{warm.py,export228.py} "$R/stage228/"
cp $D/*.py "$R/"; rm -f "$R/adni_width.py"; cp "$AW" "$R/stage90/adni_width.py"; rm -rf "$R/reference"; cp -r $D/reference "$R/"
ln -sfn "$ROOT/out/regional_pilot_20261028/shim" "$M/out/regional_pilot_20261028/shim"
for p in training models data eval utils; do ln -sfn "$ROOT/$p" "$M/$p"; done
[ -e "$R/adni/stage330/DONE_cut" ] || { cp -al "$FROM"/bank_n4_{192,96} "$R/adni/" && cp -al "$FROM/stage330/boxes" "$R/adni/stage330/" && cp "$FROM/stage330/DONE_cut" "$R/adni/stage330/"; }

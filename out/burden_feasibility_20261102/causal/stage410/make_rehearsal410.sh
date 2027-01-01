#!/bin/bash
# Stage 410's rehearsal folder on made-up people, laid out like the cluster's checkout. Processors only.   bash make_rehearsal410.sh
set -euo pipefail
S=$(cd "$(dirname "$0")" && pwd) C=$(dirname "$S") U=$(dirname "$(dirname "$S")") ROOT=$(cd "$S/../../../.." && pwd) D=out/burden_feasibility_20261102
PY=/home/ng24/miniconda3/envs/monai_env/bin/python W=/data/natalia/stage410_trial M=/data/natalia/stage410_trial/checkout
[ ! -e "$W" ] || { echo "$W exists"; exit 1; }
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
mkdir -p "$M/$D/adni" "$M/$D/stage410" "$M/out/regional_pilot_20261028"
cp "$U"/*.py "$M/$D/"; cp -r "$U/reference" "$M/$D/"
for s in 353 301 228 90 384 371 260 281 187 251 208 355 165 156; do mkdir -p "$M/$D/stage$s"; cp "$C/stage$s"/*.py "$C/stage$s"/*.json "$M/$D/stage$s/" 2> /dev/null || true; done
mkdir -p "$M/$D/stage304/quick"; cp "$C"/stage304/quick/*.py "$C"/stage304/quick/*.json "$M/$D/stage304/quick/"
cp -r "$C"/stage371/cluster_code/. "$M/$D/"  # helper files whose cluster copy is older than this PC's (stage 371)
ln -s "$ROOT/out/regional_pilot_20261028/shim" "$M/out/regional_pilot_20261028/shim"
for p in training models eval utils; do ln -s "$ROOT/$p" "$M/$p"; done
mkdir "$M/data"; for f in "$ROOT"/data/*.py; do ln -s "$f" "$M/data/"; done
cp "$S"/{nets410.py,run_args.json} "$M/$D/stage410/"
"$PY" "$S/world410.py" "$M"
cd "$M"
SHIM=out/regional_pilot_20261028/shim
PYTHONPATH=$D/stage353:$D/stage90:$D:$SHIM:. "$PY" "$D/stage410/nets410.py"
one() { # FOLDER FILES
    PYTHONPATH=$D/stage228:$D/stage90:$D:$SHIM:. "$PY" "$D/stage228/export228.py" "$1" "$2" | tail -n 1; }
for s in 42 1 2; do
    n=adni_n4_96_codebatch_predict0_c512_20k_j1p5
    for k in 333:aeenc 344:aerecon; do one "$D/adni/stage${k%%:*}/exports" "$D/adni/runs/${n}_${k##*:}_scanonly_s$s"; f=$D/adni/stage${k%%:*}/exports/${n}_${k##*:}_scanonly_s$s; mv "$f.npz" "${f}_step20000.npz"; done
    one "$D/adni/stage353/exports" "$D/adni/stage353/ckpt/adni_n4_96_uniform_lr3e4_predict0_c512_40k_j1p5_aerecon_scanonly_s${s}_step40000"
done
echo "REHEARSAL FOLDER MADE: $M"

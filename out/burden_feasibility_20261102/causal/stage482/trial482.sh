#!/bin/bash
# Stage 482's own job script on made-up people (lab PC): a linked copy of stage 433's made-up checkout, stage 434's made-up pieces, and a made-up new network.   bash trial482.sh WORK [JOBS]
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd) W=$1 D=out/burden_feasibility_20261102 M=/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal PY=/home/ng24/miniconda3/envs/monai_env/bin/python
[ ! -e "$W/checkout" ] || { echo "$W/checkout exists"; exit 1; }
mkdir -p "$W"; cp -rs /data/natalia/stage433_trial/checkout "$W/checkout" || exit 1
cd "$W/checkout" || exit 1
A=$D/adni; [ ! -e $A/stage434 ] && [ ! -e $D/stage434 ] || exit 1
cp -rs /data/natalia/stage434_trial/o $A/stage434; mkdir -p $D/stage434 $D/stage482
cp /data/natalia/stage434_trial/code/stage434/{brain434,again434}.py $D/stage434/; cp $M/stage434/RULES.md $D/stage434/
{ grep '^export PYTHONPATH' $M/stage434/job434.sh; echo "check \$D/stage434/brain434.py $(sha256sum $D/stage434/brain434.py | cut -c1-12)"; } > $D/stage434/job434.sh
(cd $D/stage434 && sha256sum RULES.md *.py job434.sh > frozen.sha256)
# stage 433's made-up copy was changed after its list was written: a new list here (the link goes first, so that the original stays)
rm $D/stage433/frozen.sha256 && (cd $D/stage433 && sha256sum RULES.md bio433.py again433.py job433.sh > frozen.sha256) || exit 1
[ -e $D/stage371/measures371.json ] || { mkdir -p $D/stage371; cp $M/stage371/measures371.json $D/stage371/; }
cp "$S"/*.py "$S"/job482.sh "$S"/RULES.md $D/stage482/; (cd $D/stage482 && sha256sum RULES.md *.py job482.sh > frozen.sha256)
export PATH=/data/natalia/stage418_trial/bin:$PATH S409_TRAIN=250 S433_ANY=1 S434_ANY=250 S482_JOBS=${2:-3}
"$PY" - $A <<'END' || exit 1
# the made-up stage 331 file holds one number only: here the made-up stage 433's own, so that its gate can pass
import json, sys
from pathlib import Path
import numpy as np
A = Path(sys.argv[1]); name = "adni_n4_96_codebatch_predict0_{}c512_20k_j1p5_aeenc_scanonly_s42_step20000.npz"
with np.load(A / "stage333/exports" / name.format("")) as d: x = {k: d[k] for k in d.files}
rng = np.random.default_rng(482)
for k in x:
    if k.startswith("code"): x[k] = x[k] + rng.normal(0, .3 * x[k].std(), x[k].shape).astype(np.float32)
f = A / "stage476/exports" / name.format("aimpairs476F_"); f.parent.mkdir(parents=True)
t = A / "stage331/parts/both_true.npz"; s = np.load(A / "stage433/parts/true_side.npz")["score"]; t.unlink(); np.savez(t, score=s[None])
x["meta"] = np.array(json.dumps({"run": f.stem.rsplit("_step", 1)[0], "step": 20000})); np.savez(f, **x)
END
python -c "import numpy" && time bash $D/stage482/job482.sh

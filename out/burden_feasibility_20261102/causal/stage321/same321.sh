#!/bin/bash
# Stage 321's strongest test of pair321.py, on the PC's GPU, one run at a time (about 3.5 GB of its memory). If a person's
# second visit is a copy of the first, pairing visits changes nothing: arm S and arm F must then train to the plain
# recipe's weights, byte for byte, neighbour rebuilds and prediction term included. 40 steps; about a minute a run.
#   bash same321.sh FOLDER          (an empty scratch folder)
set -euo pipefail
OUT=$(realpath "${1:?usage: same321.sh FOLDER}")
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102 S=$PWD/out/burden_feasibility_20261102/causal/stage321
PY=${PY:-/home/ng24/miniconda3/envs/monai_env/bin/python}
BANK=$D/bank_causal_nofield_fixedpos
export PYTHONPATH=$D/causal/stage301:$D:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=2 PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1
FLAGS="--pool tail --t1key t1_04 --code-batches 20 --code-neighbours 31 --residual --jitter 2 --rotate 3 --patch-weight 0
    --content-units 10 --contrastive-loss-type infonce --predict-weight 1 --seed 66 --test-subjects 100"
mkdir "$OUT/visits" "$OUT/runs"
ln -s "$PWD/$BANK" "$OUT/visits/r00"
echo "$(date +%T) plain"
"$PY" $D/causal/stage301/warm.py $BANK "$OUT/runs/plain" cold 40 40 $FLAGS > "$OUT/plain.log" 2>&1
for arm in S F; do
    echo "$(date +%T) $arm"
    "$PY" - "$S" $arm r00 "$OUT/visits" $BANK "$OUT/runs/x_visits_${arm}_r00_s66" cold 40 40 $FLAGS > "$OUT/$arm.log" 2>&1 <<'PYTHON'
import sys

sys.path.insert(0, sys.argv[1])
import pair321

pair321.SIZES["r00"] = 1.0  # here the second visit is the first
sys.exit(pair321.train(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:]))
PYTHON
done
"$PY" - "$OUT" <<'PYTHON'
import re
import sys

import torch


def tensors(tree, path=""):
    if torch.is_tensor(tree):
        yield path, tree
    elif isinstance(tree, dict):
        for k, v in tree.items():
            yield from tensors(v, f"{path}/{k}")
    elif isinstance(tree, (list, tuple)):
        for k, v in enumerate(tree):
            yield from tensors(v, f"{path}/{k}")


out, bad = sys.argv[1], 0
losses = lambda name: re.findall(r"^step .*", open(f"{out}/{name}.log").read(), re.M)
plain = dict(tensors(torch.load(f"{out}/runs/plain/model.pt", map_location="cpu")))
for arm in "SF":
    ours = dict(tensors(torch.load(f"{out}/runs/x_visits_{arm}_r00_s66/model.pt", map_location="cpu")))
    same = plain.keys() == ours.keys() and all(torch.equal(plain[k], ours[k]) for k in plain)
    text = open(f"{out}/{arm}.log").read()
    drew = re.search(r"visits: (\d+) batches in this start, ([.\d]+)", text)
    ok = same and losses("plain") == losses(arm) and drew and drew.group(1) == "40" and "gate 2 passes" in text
    print(f"arm {arm}: {len(ours)} saved tensors {'equal' if same else 'DIFFER from'} the plain recipe's; "
          f"{drew.group(0) if drew else 'no visit was drawn'}")
    bad += not ok
print("SAME " + ("FAILS" if bad else "passes"))
sys.exit(bad)
PYTHON

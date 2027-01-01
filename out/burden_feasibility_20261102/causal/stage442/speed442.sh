#!/bin/bash
# Stage 442: seconds a step and memory of the three arms against the two saved recipes, through the job's own path (whole442.py), on made-up 96^3 scans on this PC's shared card. Each is run twice, in turn.
set -uo pipefail
cd "$(dirname "$0")/../../../.." || exit 1
S=/data/natalia/stage442/speed D=out/burden_feasibility_20261102 PY=/home/ng24/miniconda3/envs/monai_env/bin/python; C=$D/causal H=$D/causal/stage442
mkdir -p $S; export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
[ -e $S/bank ] || $PY - "$S" <<'P'
import sys, numpy as np
from pathlib import Path
sys.path.insert(0, "out/burden_feasibility_20261102/causal/stage353")
import world353 as W
src = Path(W.__file__).read_text().replace("k, number = Path(out), np.random.default_rng(353), 8, 0", "k, number = Path(out), np.random.default_rng(353), 16, 0")
g = {"__name__": "w"}; exec(compile(src, "w", "exec"), g); g["bank"](sys.argv[1] + "/bank")
n = {s: len(np.load(f"{sys.argv[1]}/bank/{s}_ids.npy")) for s in ("train", "val")}
np.savez(sys.argv[1] + "/groups.npz", names=np.array(["one", "two"]), **{s: np.arange(k) % 2 for s, k in n.items()})
P
BASE=(--pool tail --t1key t1 --real --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 512 --keep-checkpoints --backbone ae --cut-residual --seed 42 --jitter 1.5)
CON=(--code-batches 500 --code-neighbours 63 --batch-size 64) AE=(--uniform --lr 3e-4 --recon-only) NEW=(--move --look strong)
go() { # NAME ARGS
    local n=$1; shift; rm -rf "$S/${n}_j1p5_"
    PYTHONPATH=$H:$C/stage333:$C/stage305:$C/stage90:$D:out/regional_pilot_20261028/shim:. $PY - "$S" "$n" "$@" > $S/$n.log 2>&1 <<'P'
import sys, runpy, torch, atexit
S, n, *more = sys.argv[1:]
atexit.register(lambda: print(f"PEAK {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB used, {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB held"))
import whole442, whole333
sys.exit(whole333.train([f"{S}/bank", f"{S}/{n}_j1p5_", "cold", "250", "250", *more]))
P
    echo "$n: $(grep -a 's/step' $S/$n.log | awk '{t=$2*substr($NF,1,length($NF)-6); if (p) printf "%.3f ", (t-p)/50; p=t}') s a step in each 50 | $(grep -a PEAK $S/$n.log) | $(grep -a '^DONE' $S/$n.log || tail -n 1 $S/$n.log | cut -c1-200)"
}
for r in ${ROUNDS:-1 2}; do
    go D_$r "${BASE[@]}" "${CON[@]}"
    go C_$r "${BASE[@]}" "${AE[@]}"
    go CF_$r "${BASE[@]}" "${CON[@]}" "${NEW[@]}" --continue-from "$S/D_1_j1p5_/model.pt"
    go AF_$r "${BASE[@]}" "${AE[@]}" "${NEW[@]}" --same-code 0.1 --continue-from "$S/C_1_j1p5_/model.pt"
    go CS_$r "${BASE[@]}" "${CON[@]}" --scanner-batches "$S/groups.npz" --continue-from "$S/D_1_j1p5_/model.pt"
done
echo SPEED DONE
